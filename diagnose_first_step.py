"""Audit the trained B readout on formal validation prefixes and exact training-prefix overlap."""
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from make_data import read_rows
from run_experiment import BATCH, write_json
from train_debug import ROOT, encode, evaluate


def main():
    dest = ROOT / "formal_run_fp16/B"
    train = read_rows(ROOT / "data/train.jsonl")
    valid = read_rows(ROOT / "data/valid.jsonl")
    tok = AutoTokenizer.from_pretrained(dest)
    model = AutoModelForCausalLM.from_pretrained(dest, dtype=torch.float32).cuda()
    head = torch.nn.Linear(model.config.hidden_size, 10).cuda()
    head.load_state_dict(torch.load(dest / "step_head.pt", weights_only=True, map_location="cuda"))
    predictions = evaluate(model, head, encode(valid, tok), valid, tok, BATCH)
    seen = {(r["start"], tuple(r["steps"][:i])) for r in train for i in range(1, len(r["steps"]))}
    operations = defaultdict(Counter)
    prefixes = defaultdict(Counter)
    examples = []
    for r, p in zip(valid, predictions, strict=True):
        for i, (gold, guess) in enumerate(zip(p["step_targets"], p["step_predictions"], strict=True), 1):
            matched = (r["start"], tuple(r["steps"][:i])) in seen
            group = prefixes[i]
            group["total"] += 1
            group["correct"] += int(guess == gold)
            group["same_parity"] += int((guess-gold) % 2 == 0)
            group["exact_prefix_seen"] += int(matched)
            if i == 1:
                op = r["operations"][0][0]
                counts = operations[op]
                counts["total"] += 1
                counts["correct"] += int(guess == gold)
                counts["same_parity"] += int((guess-gold) % 2 == 0)
                if guess != gold and sum(e["op"] == op for e in examples) < 3:
                    examples.append(dict(id=r["id"], op=op, start=r["start"], text=r["steps"][0],
                                         expected=gold, readout=guess))
    out = ROOT / "length_pilot_fp16"
    out.mkdir(exist_ok=True)
    write_json(out / "formal_B_first_step.json", dict(groups=operations, prefixes=prefixes, examples=examples))
    print(dict(operations), dict(prefixes))


if __name__ == "__main__":
    main()
