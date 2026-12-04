"""Compare two length distributions on matched A/B runs. Only development items are scored."""
import json
import random
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from make_data import key, pilot_keys, read_rows
from make_debug_data import make_example
from run_experiment import BATCH, fit, write_json
from train_debug import BASE, ROOT, encode, evaluate

OUT = ROOT / "length_pilot_fp16"


def build_data():
    rng = random.Random(1354)
    pool = read_rows(ROOT / "data/train.jsonl")
    valid = read_rows(ROOT / "data/valid.jsonl")
    used = pilot_keys()
    for folder in ("data", "smoke_data"):
        for split in ("train", "valid", "test", "swap"):
            used.update(key(r["start"], r["operations"]) for r in read_rows(ROOT / folder / f"{split}.jsonl"))
    for length, count in [(1, 30), (2, 100), (3, 100)] + [(n, 50) for n in range(9, 17)]:
        i = 0
        while i < count:
            start = rng.randrange(10)
            ops = []
            for _ in range(length):
                op = rng.choice(["add", "sub", "neg"])
                ops.append((op, 0 if op == "neg" else rng.randint(1, 9)))
            signature = key(start, ops)
            if signature in used:
                continue
            used.add(signature)
            row = make_example(i, start, ops, rng)
            valid.append(dict(row, id=f"pilot-valid-{length}-{i}"))
            i += 1
    dev_keys = {key(r["start"], r["operations"]) for r in valid}
    rng.shuffle(pool)
    original, mixed = [], []
    for r in pool:
        i = len(original)
        length = 1 + (i//2)%3 if i%2 == 0 else len(r["steps"])
        ops = r["operations"][:length]
        if key(r["start"], ops) in dev_keys:
            continue
        original.append(r)
        mixed.append(dict(r, steps=r["steps"][:length], states=r["states"][:length],
                          operations=ops, answer=r["states"][length-1]))
        if len(original) == 4096:
            break
    assert len(original) == len(mixed) == 4096
    for rows in (original, mixed):
        assert not dev_keys.intersection(key(r["start"], r["operations"]) for r in rows)
    return {"original": original, "mixed": mixed}, valid


def main():
    OUT.mkdir(exist_ok=True)
    training, valid = build_data()
    tok = AutoTokenizer.from_pretrained(BASE)
    dev_data = encode(valid, tok)
    summary = {}
    for condition, rows in training.items():
        train_data = encode(rows, tok)
        for name in ("A", "B"):
            dest = OUT / condition
            fit(name, rows, train_data, valid, dev_data, tok, dest, epochs=1)
            model = AutoModelForCausalLM.from_pretrained(dest / name, dtype=torch.float32).cuda()
            preds = evaluate(model, None, dev_data, valid, tok, BATCH)
            counts, totals, outputs = Counter(), Counter(), Counter()
            with (dest / name / "development.jsonl").open("w", encoding="utf-8") as file:
                for r, pred in zip(valid, preds, strict=True):
                    n = len(r["steps"])
                    totals[n] += 1
                    counts[n] += pred["correct"]
                    outputs[pred["emitted"]] += 1
                    file.write(json.dumps(dict(id=r["id"], length=n, answer=r["answer"],
                                               emitted=pred["emitted"], correct=pred["correct"]))+"\n")
            summary[f"{condition}/{name}"] = {
                "by_length": {n: [counts[n], totals[n]] for n in sorted(totals)},
                "output_counts": outputs,
            }
            write_json(OUT / "summary.json", summary)
            print(condition, name, summary[f"{condition}/{name}"], flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
