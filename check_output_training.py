"""Re-run short-stage A with an FP32 output projection, with and without vocabulary restriction."""
import argparse
import random
from collections import Counter

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from make_data import read_rows
from run_experiment import BATCH, write_json
from train_debug import BASE, ROOT, SEED, encode


def scores(model, data, indices, digit_ids, new_head):
    ids, mask, targets = (x[indices] for x in data[:3])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.gpt_neox(ids, attention_mask=mask, use_cache=False).last_hidden_state
    last = h[torch.arange(len(indices), device=ids.device), mask.sum(1) - 1].float()
    logits = model.embed_out(last) if new_head is None else new_head(last)
    if digit_ids is not None:
        if new_head is None:
            logits = logits[:, digit_ids]
        targets = (targets[:, None] == digit_ids).long().argmax(1)
    return logits, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ["ten_digits_fp32", "full_vocab_fp32", "new_head_fp32"]
    parser.add_argument("--mode", choices=modes)
    args = parser.parse_args()
    dest = ROOT / "output_audit"
    dest.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    digit_ids = torch.tensor([tok.encode(" "+str(i), add_special_tokens=False)[0]
                              for i in range(10)], device="cuda")
    rows = {s: read_rows(ROOT / "short_stage" / f"{s}.jsonl") for s in ("train", "test")}
    data = {s: encode(r, tok) for s, r in rows.items()}
    for mode in ([args.mode] if args.mode else modes):
        choices = None if mode == "full_vocab_fp32" else digit_ids
        torch.manual_seed(SEED)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda().train()
        new_head = torch.nn.Linear(model.config.hidden_size, 10).cuda() if mode == "new_head_fp32" else None
        params = list(model.parameters()) + (list(new_head.parameters()) if new_head is not None else [])
        opt = torch.optim.AdamW(params, lr=5e-5)
        schedule = get_cosine_schedule_with_warmup(opt, 50, 1000)
        rng = random.Random(SEED)
        for epoch in range(4):
            order = list(range(len(rows["train"])))
            rng.shuffle(order)
            for i in range(0, len(order), BATCH):
                opt.zero_grad(set_to_none=True)
                logits, targets = scores(model, data["train"], order[i:i+BATCH], choices, new_head)
                loss = F.cross_entropy(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                schedule.step()
            print(mode, "epoch", epoch + 1, flush=True)
        model.eval()
        result = {}
        with torch.inference_mode():
            for split, examples in rows.items():
                counts = Counter()
                for i in range(0, len(examples), BATCH):
                    indices = list(range(i, min(i+BATCH, len(examples))))
                    logits, targets = scores(model, data[split], indices, choices, new_head)
                    for j, ok in zip(indices, logits.argmax(1).eq(targets).tolist(), strict=True):
                        counts[len(examples[j]["steps"])] += ok
                result[split] = {n: {"correct": counts[n], "total": sum(len(r["steps"]) == n for r in examples)}
                                 for n in (1, 2)}
        print(mode, result, flush=True)
        write_json(dest / f"{mode}.json", result)
        del model, opt, schedule, logits, loss, params, new_head
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
