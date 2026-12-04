"""First curriculum gate: matched FP16 A/B training on one- and two-step tasks."""
from collections import Counter
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from make_data import key
from make_debug_data import make_example
from run_experiment import BATCH, fit, write_json
from train_debug import BASE, ROOT, encode, evaluate

OUT = ROOT / "short_stage_fp16"


def transitions(row):
    return [key(start, [op]) for start, op in
            zip([row["start"], *row["states"][:-1]], row["operations"], strict=True)]


def draw(rng, length):
    ops = []
    for _ in range(length):
        kind = rng.choice(["add", "sub", "neg"])
        ops.append((kind, 0 if kind == "neg" else rng.randint(1, 9)))
    return make_example(0, rng.randrange(10), ops, rng)


def make_split():
    rng = random.Random(13543)
    train, test = [], []
    held_out = set()
    unseen_transitions = set()
    for n, quota in [(1, 2), (2, 12)]:
        counts = Counter()
        while sum(counts.values()) < 10 * quota:
            r = draw(rng, n)
            signature = key(r["start"], r["operations"])
            if (counts[r["answer"]] >= quota or signature in held_out
                    or unseen_transitions.intersection(transitions(r))):
                continue
            test.append(r)
            counts[r["answer"]] += 1
            held_out.add(signature)
        if n == 1:
            unseen_transitions.update(held_out)
    for n in (1, 2):
        counts = Counter()
        while sum(counts.values()) < 1000:
            r = draw(rng, n)
            if (counts[r["answer"]] >= 100 or key(r["start"], r["operations"]) in held_out
                    or unseen_transitions.intersection(transitions(r))):
                continue
            train.append(r)
            counts[r["answer"]] += 1
    known = {t for r in train for t in transitions(r)}
    assert unseen_transitions.isdisjoint(known)
    assert all(set(transitions(r)) <= known for r in test if len(r["steps"]) == 2)
    for name, rows in (("train", train), ("test", test)):
        rng.shuffle(rows)
        for i, r in enumerate(rows):
            r["id"] = f"{name}-{i}"
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    return train, test


def main():
    OUT.mkdir(exist_ok=True)
    train, test = make_split()
    tok = AutoTokenizer.from_pretrained(BASE)
    train_data, test_data = encode(train, tok), encode(test, tok)
    # Monitor a fixed training subset. Test items are scored only after training.
    monitor = train[:160]
    monitor_data = encode(monitor, tok)
    metrics = {}
    for name in ("A", "B"):
        fit(name, train, train_data, monitor, monitor_data, tok, OUT, epochs=16)
        model = AutoModelForCausalLM.from_pretrained(OUT/name, dtype=torch.float32).cuda()
        metrics[name] = {}
        for split, rows, data in (("train", train, train_data), ("test", test, test_data)):
            predictions = evaluate(model, None, data, rows, tok, BATCH)
            write_json(OUT/name/f"{split}_predictions.json", predictions)
            for n in (1, 2):
                group = [p for r, p in zip(rows, predictions, strict=True) if len(r["steps"]) == n]
                metrics[name][f"{split}_{n}"] = dict(correct=sum(p["correct"] for p in group),
                    total=len(group), emitted=Counter(p["emitted"] for p in group))
        print(name, metrics[name], flush=True)
        write_json(OUT / "metrics.json", metrics)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
