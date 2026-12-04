"""Train matched A/B models, then score their saved checkpoints with auxiliary heads disabled."""
import argparse
import json
import math
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from make_data import read_rows
from train_debug import BASE, BATCH, LEARNING_RATE, ROOT, SEED, TRAIN_BATCH, encode, evaluate, train_batch


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def fit(name, train_rows, train_data, valid_rows, valid_data, tok, output, epochs, lr=LEARNING_RATE):
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda()
    head = torch.nn.Linear(model.config.hidden_size, 10).cuda() if name == "B" else None
    params = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    total = epochs * math.ceil(len(train_rows)/TRAIN_BATCH)
    scheduler = get_cosine_schedule_with_warmup(opt, max(1, round(0.05*total)), total)
    rng = random.Random(SEED)
    step, history = 0, []
    skipped = 0
    dest = output / name
    dest.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs+1):
        model.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for offset in range(0, len(order), TRAIN_BATCH):
            updated = train_batch(model, head, train_data, order[offset:offset+TRAIN_BATCH], params, opt, scaler)
            if not updated:
                skipped += 1
                continue
            scheduler.step()
            step += 1
            if step % 250 == 0:
                print(f"{name} update {step}/{total}", flush=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        results = evaluate(model, None, valid_data, valid_rows, tok, BATCH)
        record = dict(epoch=epoch, step=step, skipped_updates=skipped, training_seconds=round(seconds, 2),
                      valid_correct=sum(r["correct"] for r in results), valid_total=len(results))
        history.append(record)
        write_json(dest / "history.json", history)
        print(name, record, flush=True)
    model.save_pretrained(dest)
    tok.save_pretrained(dest)
    if head is not None:
        torch.save(head.state_dict(), dest / "step_head.pt")


def score(rows):
    return dict(correct=sum(r["correct"] for r in rows), total=len(rows))


def test_saved(name, splits, tok, dest):
    model = AutoModelForCausalLM.from_pretrained(dest, dtype=torch.float32).cuda()
    table = {}
    with (dest / "test_predictions.jsonl").open("w", encoding="utf-8") as file:
        for split, (rows, data) in splits.items():
            results = evaluate(model, None, data, rows, tok, BATCH)
            for r, pred in zip(rows, results, strict=True):
                record = dict(id=r["id"], split=split, length=len(r["states"]), pair_id=r["pair_id"],
                              source_id=r.get("source_id"), answer=r["answer"], emitted=pred["emitted"],
                              correct=pred["correct"])
                file.write(json.dumps(record)+"\n")
                table[r["id"]] = record
    metrics = {}
    test = [r for r in table.values() if r["split"]=="test"]
    metrics["by_length"] = {n: score([r for r in test if r["length"]==n]) for n in range(4,17)}
    metrics["short"] = score([r for r in test if r["length"]<=8])
    metrics["long"] = score([r for r in test if r["length"]>8])
    pairs = {}
    for r in table.values():
        if r["split"]=="swap":
            pairs.setdefault(r["pair_id"], []).append(r["correct"])
    assert all(len(pair)==2 for pair in pairs.values())
    metrics["swap_both"] = dict(correct=sum(all(pair) for pair in pairs.values()), total=len(pairs))
    for split in ("unseen","story"):
        rows = [r for r in table.values() if r["split"]==split]
        metrics[split] = score(rows)
        metrics[split+"_original"] = score([table[r["source_id"]] for r in rows])
    print(name, json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="use separate pilot data and 25 updates per model")
    parser.add_argument("--evaluate-only", action="store_true", help="score the saved A/B checkpoints")
    args = parser.parse_args()
    folder = ROOT / ("smoke_data" if args.smoke else "data")
    output = ROOT / ("smoke_run_fp16" if args.smoke else "formal_run_fp16")
    tok = AutoTokenizer.from_pretrained(BASE)
    if not args.evaluate_only:
        train_rows = read_rows(folder / "train.jsonl")
        valid_rows = read_rows(folder / "valid.jsonl")
        train_data = encode(train_rows, tok)
        valid_data = encode(valid_rows, tok)
        for name in ("A", "B"):
            fit(name, train_rows, train_data, valid_rows, valid_data, tok, output, 1 if args.smoke else 3)
            torch.cuda.empty_cache()
        del train_data, valid_data
    splits = {}
    for split in ("test", "swap", "unseen", "story"):
        rows = read_rows(folder / f"{split}.jsonl")
        splits[split] = (rows, encode(rows, tok))
    metrics = {name: test_saved(name, splits, tok, output / name) for name in ("A", "B")}
    write_json(output / "metrics.json", metrics)


if __name__ == "__main__":
    main()
