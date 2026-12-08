"""Replicate formal FP16 A/B training across 3 seeds (354, 355, 356) and evaluate in strict FP32."""
import json
import math
import random
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from make_data import read_rows
from run_experiment import write_json
from train_debug import BASE, BATCH, LEARNING_RATE, ROOT, TRAIN_BATCH, encode, evaluate, train_batch

SEEDS = (354, 355, 356)
BUCKETS = ("4-8", "9-12", "13-16", "all_2600", "unseen", "story")
SWAP_KEYS = (
    "swap_both",
    "swap_both_rate",
    "swap_both_parity",
    "swap_both_parity_rate",
    "swap_same_pred",
    "swap_same_pred_rate",
)


def fit_with_seed(name, seed, train_rows, train_data, valid_rows, valid_data, tok, output_dir, epochs=3, lr=LEARNING_RATE):
    """Train model A or B from the pretrained Pythia-160M checkpoint using the given seed."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda()
    head = torch.nn.Linear(model.config.hidden_size, 10).cuda() if name == "B" else None
    params = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    opt = torch.optim.AdamW(params, lr=lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    total = epochs * math.ceil(len(train_rows) / TRAIN_BATCH)
    scheduler = get_cosine_schedule_with_warmup(opt, max(1, round(0.05 * total)), total)
    rng = random.Random(seed)
    step, skipped, history = 0, 0, []
    dest = output_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for offset in range(0, len(order), TRAIN_BATCH):
            updated = train_batch(model, head, train_data, order[offset:offset + TRAIN_BATCH], params, opt, scaler)
            if not updated:
                skipped += 1
                continue
            scheduler.step()
            step += 1
            if step % 250 == 0:
                print(f"seed={seed} {name} update {step}/{total}", flush=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        results = evaluate(model, None, valid_data, valid_rows, tok, BATCH)
        record = dict(
            epoch=epoch,
            step=step,
            skipped_updates=skipped,
            training_seconds=round(seconds, 2),
            valid_correct=sum(r["correct"] for r in results),
            valid_total=len(results),
        )
        history.append(record)
        write_json(dest / "history.json", history)
        print(f"seed={seed} {name} {record}", flush=True)
    if head is not None:
        torch.save(head.state_dict(), dest / "step_head.pt")
    del opt, scaler, scheduler, head, params
    return model


def _is_parity_match(record):
    text = record["emitted"].strip()
    return text.isdigit() and (int(text) - record["answer"]) % 2 == 0


def _is_mod5_match(record):
    text = record["emitted"].strip()
    return text.isdigit() and (int(text) - record["answer"]) % 5 == 0


def bucket_stats(rows):
    """Compute exact, parity, conditional exact|parity, and mod-5 metrics for a split bucket."""
    total = len(rows)
    exact = sum(1 for r in rows if r["correct"])
    parity = sum(1 for r in rows if _is_parity_match(r))
    mod5 = sum(1 for r in rows if _is_mod5_match(r))
    return dict(
        total=total,
        exact=exact,
        exact_rate=exact / total if total else 0.0,
        parity=parity,
        parity_rate=parity / total if total else 0.0,
        exact_given_parity=exact / parity if parity else 0.0,
        mod5=mod5,
        mod5_rate=mod5 / total if total else 0.0,
    )


@torch.inference_mode()
def eval_fp32_all_splits(model, splits, tok, pred_path):
    """Evaluate a model in strict FP32 across test, swap, unseen, and story splits."""
    torch.set_float32_matmul_precision("highest")
    model.eval()
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    records_by_split = {}
    with pred_path.open("w", encoding="utf-8") as file:
        for split in ("test", "swap", "unseen", "story"):
            rows, data = splits[split]
            ids, mask, targets, _, _ = data
            split_records = []
            for start in range(0, len(rows), BATCH):
                stop = min(start + BATCH, len(rows))
                batch_mask = mask[start:stop]
                hidden = model.gpt_neox(
                    input_ids=ids[start:stop],
                    attention_mask=batch_mask,
                    use_cache=False,
                ).last_hidden_state
                idx = torch.arange(stop - start, device=ids.device)
                logits = model.embed_out(hidden[idx, batch_mask.sum(1) - 1])
                best, predicted = logits.max(dim=-1)
                tied = (logits == best[:, None]).sum(1)
                for i, (token, n_tied) in enumerate(zip(predicted.tolist(), tied.tolist())):
                    row = rows[start + i]
                    emitted = tok.decode([token])
                    correct = token == targets[start + i].item()
                    record = dict(
                        id=row["id"],
                        split=split,
                        length=len(row["states"]),
                        pair_id=row.get("pair_id"),
                        source_id=row.get("source_id"),
                        answer=row["answer"],
                        token_id=token,
                        emitted=emitted,
                        correct=correct,
                        top_tie_count=n_tied,
                    )
                    file.write(json.dumps(record) + "\n")
                    split_records.append(record)
            records_by_split[split] = split_records

    test_rows = records_by_split["test"]
    metrics = {
        "4-8": bucket_stats([r for r in test_rows if 4 <= r["length"] <= 8]),
        "9-12": bucket_stats([r for r in test_rows if 9 <= r["length"] <= 12]),
        "13-16": bucket_stats([r for r in test_rows if 13 <= r["length"] <= 16]),
        "all_2600": bucket_stats(test_rows),
        "unseen": bucket_stats(records_by_split["unseen"]),
        "story": bucket_stats(records_by_split["story"]),
        "by_length": {str(n): bucket_stats([r for r in test_rows if r["length"] == n]) for n in range(4, 17)},
    }
    pairs = {}
    for r in records_by_split["swap"]:
        pairs.setdefault(r["pair_id"], []).append(r)
    assert all(len(pair) == 2 for pair in pairs.values())
    n_pairs = len(pairs)
    swap_both = sum(1 for a, b in pairs.values() if a["correct"] and b["correct"])
    swap_both_parity = sum(1 for a, b in pairs.values() if _is_parity_match(a) and _is_parity_match(b))
    swap_same_pred = sum(1 for a, b in pairs.values() if a["emitted"] == b["emitted"])
    metrics["swap"] = dict(
        total=n_pairs,
        swap_both=swap_both,
        swap_both_rate=swap_both / n_pairs if n_pairs else 0.0,
        swap_both_parity=swap_both_parity,
        swap_both_parity_rate=swap_both_parity / n_pairs if n_pairs else 0.0,
        swap_same_pred=swap_same_pred,
        swap_same_pred_rate=swap_same_pred / n_pairs if n_pairs else 0.0,
    )
    return metrics


def summarize_values(vals):
    """Return mean, sample std (ddof=1), and raw seed values."""
    return dict(
        mean=statistics.mean(vals),
        std=statistics.stdev(vals) if len(vals) > 1 else 0.0,
        values=vals,
    )


def aggregate_seeds(all_metrics):
    """Aggregate scalar metrics across seeds for models A and B."""
    summary = {"seeds": list(SEEDS), "models": {}}
    bucket_keys = ("exact", "exact_rate", "parity", "parity_rate", "exact_given_parity", "mod5", "mod5_rate")
    for name in ("A", "B"):
        model_summary = {}
        for bucket in BUCKETS:
            model_summary[bucket] = {
                k: summarize_values([all_metrics[s][name][bucket][k] for s in SEEDS])
                for k in bucket_keys
            }
        model_summary["by_length"] = {
            str(n): {
                k: summarize_values([all_metrics[s][name]["by_length"][str(n)][k] for s in SEEDS])
                for k in bucket_keys
            }
            for n in range(4, 17)
        }
        model_summary["swap"] = {
            k: summarize_values([all_metrics[s][name]["swap"][k] for s in SEEDS])
            for k in SWAP_KEYS
        }
        summary["models"][name] = model_summary
    return summary


def print_summary_table(summary):
    """Print a compact 3-seed mean +/- std table."""
    print("\n=== 3-Seed FP32 Summary (mean +/- std) ===", flush=True)
    for bucket in BUCKETS:
        row_parts = []
        for name in ("A", "B"):
            m = summary["models"][name][bucket]
            ex = m["exact_rate"]
            pa = m["parity_rate"]
            ep = m["exact_given_parity"]
            m5 = m["mod5_rate"]
            row_parts.append(
                f"{name}: exact={ex['mean']*100:5.1f}+/-{ex['std']*100:4.1f}% "
                f"parity={pa['mean']*100:5.1f}+/-{pa['std']*100:4.1f}% "
                f"ex|par={ep['mean']*100:5.1f}+/-{ep['std']*100:4.1f}% "
                f"mod5={m5['mean']*100:5.1f}+/-{m5['std']*100:4.1f}%"
            )
        print(f"[{bucket:8s}] " + " | ".join(row_parts), flush=True)
    for name in ("A", "B"):
        sw = summary["models"][name]["swap"]
        sb = sw["swap_both"]
        sbp = sw["swap_both_parity"]
        ssp = sw["swap_same_pred"]
        print(
            f"[swap {name}] both={sb['mean']:.2f}+/-{sb['std']:.2f}/200 "
            f"both_parity={sbp['mean']:.2f}+/-{sbp['std']:.2f}/200 "
            f"same_pred={ssp['mean']:.2f}+/-{ssp['std']:.2f}/200",
            flush=True,
        )


def main():
    out_root = ROOT / "formal_run_fp16_seeds"
    out_root.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)

    splits = {}
    for split in ("test", "swap", "unseen", "story"):
        rows = read_rows(ROOT / "data" / f"{split}.jsonl")
        splits[split] = (rows, encode(rows, tok))

    all_metrics = {}

    # Seed 354: evaluate existing saved formal_run_fp16 checkpoints in strict FP32.
    seed_354_dir = out_root / "seed_354"
    seed_354_dir.mkdir(parents=True, exist_ok=True)
    metrics_354 = {}
    for name in ("A", "B"):
        ckpt_dir = ROOT / "formal_run_fp16" / name
        model = AutoModelForCausalLM.from_pretrained(ckpt_dir, dtype=torch.float32).cuda()
        metrics_354[name] = eval_fp32_all_splits(
            model, splits, tok, seed_354_dir / name / "test_predictions_fp32.jsonl"
        )
        del model
        torch.cuda.empty_cache()
    assert metrics_354["A"]["all_2600"]["exact"] == 286, f"Unexpected A exact: {metrics_354['A']['all_2600']['exact']}"
    assert metrics_354["B"]["all_2600"]["exact"] == 407, f"Unexpected B exact: {metrics_354['B']['all_2600']['exact']}"
    write_json(seed_354_dir / "metrics_fp32.json", metrics_354)
    all_metrics[354] = metrics_354
    print("Verified seed=354 FP32 baseline: A=286/2600, B=407/2600", flush=True)

    # Seeds 355 and 356: train A and B from scratch with FP16 and evaluate in strict FP32.
    train_rows = read_rows(ROOT / "data" / "train.jsonl")
    valid_rows = read_rows(ROOT / "data" / "valid.jsonl")
    train_data = encode(train_rows, tok)
    valid_data = encode(valid_rows, tok)

    for seed in (355, 356):
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_metrics = {}
        for name in ("A", "B"):
            model = fit_with_seed(name, seed, train_rows, train_data, valid_rows, valid_data, tok, seed_dir)
            seed_metrics[name] = eval_fp32_all_splits(
                model, splits, tok, seed_dir / name / "test_predictions_fp32.jsonl"
            )
            del model
            torch.cuda.empty_cache()
        write_json(seed_dir / "metrics_fp32.json", seed_metrics)
        all_metrics[seed] = seed_metrics
        print(f"Completed seed={seed} FP32 eval.", flush=True)

    summary = aggregate_seeds(all_metrics)
    write_json(out_root / "summary_3seeds_fp32.json", summary)
    print_summary_table(summary)


if __name__ == "__main__":
    main()
