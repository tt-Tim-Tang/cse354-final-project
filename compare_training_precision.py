"""Matched one-step A runs: autocast the entire model, retain FP32 master weights."""
import random
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from make_data import read_rows
from run_experiment import write_json
from train_debug import BASE, ROOT, SEED, encode, forward

BATCH = 32
LR = 2e-5
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@torch.inference_mode()
def score(model, data, precision):
    model.eval()
    correct = 0
    for start in range(0, len(data[0]), BATCH):
        indices = list(range(start, min(start+BATCH, len(data[0]))))
        with torch.autocast("cuda", dtype=precision, enabled=precision != torch.float32):
            _, pred, _ = forward(model, None, data, indices)
        correct += (pred == data[2][indices]).sum().item()
    return correct


@torch.inference_mode()
def score_original_prompts(model, tok):
    rows = read_rows(ROOT / "debug_run/heldout_pilot.jsonl")
    result = {}
    for name, dtype in DTYPES.items():
        emitted = Counter()
        correct = 0
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i+BATCH]
            x = tok([r["prompt"] for r in batch], padding=True, add_special_tokens=False,
                    return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=dtype, enabled=name!="fp32"):
                h = model.gpt_neox(**x, use_cache=False).last_hidden_state
                logits = model.embed_out(h[torch.arange(len(batch), device="cuda"), x.attention_mask.sum(1)-1])
            for r, token in zip(batch, logits.argmax(-1).tolist(), strict=True):
                text = tok.decode([token])
                emitted[text] += 1
                correct += text == " "+str(r["answer"])
        result[name] = dict(correct=correct, total=len(rows), outputs=emitted)
    return result


def main():
    dest = ROOT / "output_audit"
    dest.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    data = {}
    for split in ("train", "test"):
        rows = [r for r in read_rows(ROOT / "short_stage" / f"{split}.jsonl") if len(r["steps"])==1]
        data[split] = encode(rows, tok)
    results = {}
    for name in ("fp16", "bf16"):
        torch.manual_seed(SEED)
        rng = random.Random(SEED)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda()
        if name == "fp16":
            base_scores = score_original_prompts(model.eval(), tok)
            print("base", base_scores, flush=True)
            write_json(dest / "base_dtype_pilot.json", base_scores)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
        history = []
        skips = 0
        for epoch in range(1, 10):
            model.train()
            order = list(range(len(data["train"][0])))
            rng.shuffle(order)
            for i in range(0, len(order), BATCH):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=DTYPES[name]):
                    loss, _, _ = forward(model, None, data["train"], order[i:i+BATCH])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skips += scaler.get_scale() < old_scale
            if epoch % 3 == 0:
                entry = dict(epoch=epoch, skipped_updates=skips,
                             train_native=score(model, data["train"], DTYPES[name]),
                             train_fp32=score(model, data["train"], torch.float32),
                             test_native=score(model, data["test"], DTYPES[name]),
                             test_fp32=score(model, data["test"], torch.float32))
                history.append(entry)
                print(name, entry, flush=True)
        results[name] = history
        write_json(dest / "full_model_dtype_comparison.json", results)
        del model, opt, loss
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
