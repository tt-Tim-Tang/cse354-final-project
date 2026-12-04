"""Run both pretrained Pythia models on the same 32 examples and fixed batch schedule."""
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "pythia-160m"
OUT = ROOT / "debug_run_fp16"
BATCH = 8  # Evaluation batch.
TRAIN_BATCH = 32
LEARNING_RATE = 2e-5
EPOCHS = 640  # Keep the existing 640-update debug budget with one full batch per epoch.
SEED = 354


def encode(rows, tok, audit_path=None):
    prompts = [r.get("intro", f"Start at {r['start']}. Work modulo 10.") + " " + "; ".join(r["steps"]) + "; Answer:" for r in rows]
    tok.pad_token = tok.eos_token
    batch = tok(prompts, padding=True, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    offsets = batch.pop("offset_mapping")
    max_intermediate = max(len(r["states"]) - 1 for r in rows)
    positions, targets, answer_ids, audit = [], [], [], []
    for row_index, (r, prompt, spans) in enumerate(zip(rows, prompts, offsets)):
        ends = [i + 1 for i, c in enumerate(prompt) if c == ";"]
        assert len(ends) == len(r["states"])
        token_at_end = {end: i for i, (_, end) in enumerate(spans.tolist()) if end}
        marks = [token_at_end[boundary] for boundary in ends]
        assert all(tok.decode([batch.input_ids[row_index, i].item()]).endswith(";") for i in marks)
        label = tok.encode(" " + str(r["answer"]), add_special_tokens=False)
        assert len(label) == 1
        assert tok.encode(prompt + " " + str(r["answer"]), add_special_tokens=False) == tok.encode(prompt, add_special_tokens=False) + label
        answer_ids.append(label[0])
        n = len(marks) - 1
        positions.append(marks[:-1] + [0] * (max_intermediate - n))
        targets.append(r["states"][:-1] + [-100] * (max_intermediate - n))
        if audit_path is not None:
            audit.append(dict(id=r["id"], prompt=prompt, intermediate=[
                dict(prefix=prompt[:end], token_index=i, target=s)
                for end, i, s in zip(ends[:-1], marks[:-1], r["states"][:-1])]))
    if audit_path is not None:
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return [x.cuda() for x in (batch.input_ids, batch.attention_mask, torch.tensor(answer_ids),
                                torch.tensor(positions), torch.tensor(targets))]


def forward(model, head, data, indices):
    ids, mask, answers, positions, states = [x[indices] for x in data]
    hidden = model.gpt_neox(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    row = torch.arange(len(indices), device=ids.device)
    logits = model.embed_out(hidden[row, mask.sum(1) - 1]).float()
    loss = F.cross_entropy(logits, answers)
    step_preds = None
    if head is not None:
        step_logits = head(hidden[row[:, None], positions]).float()
        step_losses = F.cross_entropy(step_logits.transpose(1, 2), states, reduction="none")
        # A one-operation question has only a final target and contributes zero auxiliary loss.
        loss = loss + (step_losses.sum(1) / states.ne(-100).sum(1).clamp_min(1)).mean()
        step_preds = step_logits.argmax(-1)
    return loss, logits.argmax(-1), step_preds


def train_batch(model, head, data, indices, params, optimizer, scaler):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        loss, _, _ = forward(model, head, data, indices)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= previous_scale


@torch.no_grad()
def evaluate(model, head, data, rows, tok, batch_size=BATCH):
    model.eval()
    results = []
    for start in range(0, len(rows), batch_size):
        indices = list(range(start, min(start + batch_size, len(rows))))
        with torch.autocast("cuda", dtype=torch.float16):
            _, preds, step_preds = forward(model, head, data, indices)
        for j, token in enumerate(preds.tolist()):
            r = rows[start + j]
            results.append(dict(id=r["id"], answer=r["answer"], emitted=tok.decode([token]),
                                correct=token == data[2][start + j].item(),
                                step_targets=r["states"][:-1],
                                step_predictions=step_preds[j, :len(r["states"])-1].tolist() if head is not None else None))
    return results


def train(name, data, rows, tok):
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda()
    head = torch.nn.Linear(model.config.hidden_size, 10).cuda() if name == "B" else None
    params = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    rng = random.Random(SEED)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(rows)))
        rng.shuffle(order)
        for start in range(0, len(rows), TRAIN_BATCH):
            train_batch(model, head, data, order[start:start+TRAIN_BATCH], params, optimizer, scaler)
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            results = evaluate(model, head, data, rows, tok)
            score = sum(r["correct"] for r in results)
            record = dict(epoch=epoch, final_correct=score, final_total=len(rows))
            if head is not None:
                pairs = [pair for r in results for pair in zip(r["step_predictions"], r["step_targets"], strict=True)]
                record.update(step_correct=sum(pred == gold for pred, gold in pairs), step_total=len(pairs))
            history.append(record)
            print(name, record, flush=True)
    dest = OUT / name
    model.save_pretrained(dest)
    tok.save_pretrained(dest)
    if head is not None:
        torch.save(head.state_dict(), dest / "step_head.pt")
    (dest / "predictions.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (dest / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    rows = [json.loads(line) for line in (ROOT / "debug32.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 32
    tok = AutoTokenizer.from_pretrained(BASE)
    data = encode(rows, tok, OUT / "alignment.json")
    for name in ("A", "B"):
        train(name, data, rows, tok)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
