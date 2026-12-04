"""Re-score the formal A/B checkpoints in FP32 on the 2,600 main test questions."""
import json
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from make_data import read_rows
from run_experiment import write_json
from train_debug import BATCH, ROOT, encode


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("highest")
    output = ROOT / "formal_run_fp16"
    rows = read_rows(ROOT / "data/test.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(output / "A")
    ids, mask, targets, _, _ = encode(rows, tokenizer)
    metrics = {}
    for name in ("A", "B"):
        folder = output / name
        model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).cuda().eval()
        counts = Counter()
        totals = Counter()
        ties = 0
        one_or_two = 0
        with (folder / "test_predictions_fp32.jsonl").open("w", encoding="utf-8") as file:
            for start in range(0, len(rows), BATCH):
                stop = min(start + BATCH, len(rows))
                batch_mask = mask[start:stop]
                hidden = model.gpt_neox(input_ids=ids[start:stop], attention_mask=batch_mask,
                                        use_cache=False).last_hidden_state
                idx = torch.arange(stop - start, device=ids.device)
                logits = model.embed_out(hidden[idx, batch_mask.sum(1) - 1])
                best, predicted = logits.max(dim=-1)
                tied = (logits == best[:, None]).sum(1)
                for i, (token, n_tied) in enumerate(zip(predicted.tolist(), tied.tolist())):
                    row = rows[start+i]
                    length = len(row["states"])
                    emitted = tokenizer.decode([token])
                    correct = token == targets[start+i].item()
                    record = dict(id=row["id"], split="test", length=length, answer=row["answer"],
                                  token_id=token, emitted=emitted, correct=correct, top_tie_count=n_tied)
                    file.write(json.dumps(record) + "\n")
                    counts[length] += int(correct)
                    totals[length] += 1
                    ties += int(n_tied > 1)
                    one_or_two += int(emitted.strip() in {"1", "2"})
        metrics[name] = dict(correct=sum(counts.values()), total=sum(totals.values()),
                             tied_top=ties, output_one_or_two=one_or_two,
                             by_length={n: dict(correct=counts[n], total=totals[n]) for n in sorted(totals)})
        print(name, metrics[name], flush=True)
        del model
    write_json(output / "metrics_fp32.json", metrics)


if __name__ == "__main__":
    main()
