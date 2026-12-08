"""Continue the saved short-stage B on the original rows and score fixed pure add/sub subsets."""
import json
import random
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from make_data import read_rows
from train_debug import ROOT, SEED, TRAIN_BATCH, LEARNING_RATE, encode, evaluate, train_batch


def arithmetic_rows(rows, length):
    return [r for r in rows if len(r["steps"]) == length and all(op != "neg" for op,_ in r["operations"])]


def offset_baseline(train, test):
    # Learn the signed offset for each English instruction from one-step training rows only.
    offsets = defaultdict(set)
    for r in arithmetic_rows(train, 1):
        offsets[r["steps"][0]].add((r["answer"] - r["start"]) % 10)
    assert all(len(values) == 1 for values in offsets.values())
    shifts = {phrase: next(iter(values)) for phrase, values in offsets.items()}
    return {n: sum((r["start"] + sum(shifts[p] for p in r["steps"])) % 10 == r["answer"]
                   for r in arithmetic_rows(test, n)) for n in (1, 2)}


def main():
    folder = ROOT / "short_stage_fp16"
    dest = ROOT / "short_budget_check"
    dest.mkdir(exist_ok=True)
    train, test = [read_rows(folder / (split + ".jsonl")) for split in ("train","test")]
    inputs = {"train": train, "test": test}
    tok = AutoTokenizer.from_pretrained(folder / "B")
    data = {s: encode(rows,tok) for s,rows in inputs.items()}
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(folder / "B",dtype=torch.float32).cuda()
    head = torch.nn.Linear(model.config.hidden_size,10).cuda()
    head.load_state_dict(torch.load(folder/"B/step_head.pt",weights_only=True,map_location="cuda"))
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params,lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda",init_scale=128.0)
    epochs = 32
    total = epochs*((len(train)+TRAIN_BATCH-1)//TRAIN_BATCH)
    sched = get_cosine_schedule_with_warmup(opt,round(0.05*total),total)
    rng = random.Random(SEED)
    for _ in range(16):
        rng.shuffle(list(range(len(train))))
    report = dict(model="short_stage_fp16/B", continuation_epochs=epochs, peak_lr=LEARNING_RATE,
                  seed=SEED, warmup_updates=round(0.05*total), batch=TRAIN_BATCH,
                  restarts_optimizer=True, scoring="original FP16 full vocabulary",
                  offset_baseline=offset_baseline(train,test), history=[])
    updates = 0
    for epoch in range(epochs+1):
        if epoch:
            model.train()
            order = list(range(len(train)))
            rng.shuffle(order)
            for i in range(0,len(order),TRAIN_BATCH):
                if train_batch(model,head,data["train"],order[i:i+TRAIN_BATCH],params,opt,scaler):
                    sched.step()
                    updates += 1
        if epoch not in (0,8,16,32):
            continue
        record = dict(total_epochs=16+epoch,additional_updates=updates)
        for split,rows in inputs.items():
            predictions = evaluate(model,None,data[split],rows,tok)
            by_id = {p["id"]:p for p in predictions}
            record[split] = {}
            for n in (1,2):
                items = arithmetic_rows(rows,n)
                record[split][n] = dict(correct=sum(by_id[r["id"]]["correct"] for r in items),total=len(items))
            if epoch == 0:
                saved = json.loads((folder/"B"/(split+"_predictions.json")).read_text())
                assert {p["id"]:p["emitted"] for p in saved} == {p["id"]:p["emitted"] for p in predictions}
            if split == "test":
                (dest/f"epoch_{16+epoch}_test_predictions.json").write_text(json.dumps(predictions,indent=2),encoding="utf-8")
        report["history"].append(record)
        (dest/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(record,flush=True)


if __name__=="__main__":
    main()
