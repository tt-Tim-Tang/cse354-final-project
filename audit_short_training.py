"""Compare the task implementation to a reference forward pass and parse labels from English."""
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from make_data import read_rows
from run_experiment import write_json
from train_debug import BASE, ROOT, encode, forward


def main():
    torch.set_num_threads(2)
    rows = (read_rows(ROOT / "short_stage/train.jsonl") + read_rows(ROOT / "short_stage/test.jsonl")
            + read_rows(ROOT / "data/train.jsonl"))
    for r in rows:
        v = r["start"]
        for text, gold in zip(r["steps"], r["states"], strict=True):
            if text in ("flip the sign", "negate the value"):
                v = -v
            elif text.startswith(("add ", "increase the value by ")):
                v += int(text.split()[-1])
            elif text.startswith(("subtract ", "decrease the value by ")):
                v -= int(text.split()[-1])
            else:
                raise ValueError(text)
            v %= 10
            assert v == gold
        assert v == r["answer"]
    tok = AutoTokenizer.from_pretrained(BASE)
    data = [t.cpu() for t in encode(rows[:8], tok)]
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cpu().eval()
    ids, mask, answers, pos, states = data
    idx = torch.arange(len(ids))
    lengths = mask.sum(1)
    full, full_mask = F.pad(ids, (0, 1), value=tok.pad_token_id), F.pad(mask, (0, 1))
    full[idx, lengths] = answers
    full_mask[idx, lengths] = 1
    labels = torch.full_like(full, -100)
    labels[idx, lengths] = answers
    with torch.no_grad():
        ref = model(full, attention_mask=full_mask, labels=labels, use_cache=False)
        loss, top, _ = forward(model, None, data, idx)
        h = model.gpt_neox(ids, attention_mask=mask, use_cache=False).last_hidden_state
        diffs = []
        for j in range(len(ids)):
            if states[j, 0] == -100:
                continue
            end = pos[j, 0].item()
            assert tok.decode([ids[j, end].item()]).endswith(";") and states[j, 0].item() == rows[j]["states"][0]
            prefix = model.gpt_neox(ids[j:j+1, :end+1], use_cache=False).last_hidden_state
            diffs.append((prefix[0, -1] - h[j, end]).abs().max().item())
        checks = dict(verified_english_labels=len(rows), reference_loss=ref.loss.item(),
                      project_loss=loss.item(), matching_top_tokens=int((ref.logits[idx, lengths-1].argmax(1) == top).sum()),
                      max_prefix_abs_difference=max(diffs))
    model.train()
    head = torch.nn.Linear(768, 10)
    params = model.gpt_neox.layers[0].attention.query_key_value.weight
    forward(model, None, data, idx)[0].backward()
    checks["final_loss_first_layer_gradient_norm"] = params.grad.norm().item()
    model.zero_grad(set_to_none=True)
    combined = forward(model, head, data, idx)[0]
    final = forward(model, None, data, idx)[0]
    (combined - final).backward()
    checks["aux_loss_first_layer_gradient_norm"] = params.grad.norm().item()
    checks["aux_head_gradient_norm"] = head.weight.grad.norm().item()
    out = ROOT / "output_audit"
    out.mkdir(exist_ok=True)
    write_json(out / "training_checks.json", checks)
    print(checks, flush=True)


if __name__ == "__main__":
    main()
