"""Five-minute TA sanity-check demo comparing Models A and B on order-swap pairs."""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from explore_dial_symmetry import infer_map
from explore_state_reuse import decode
from make_data import read_rows
from train_debug import ROOT


def load_model(folder, with_head=False):
    tok = AutoTokenizer.from_pretrained(folder)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).cuda().eval()
    head = None
    if with_head:
        head = torch.nn.Linear(model.config.hidden_size, 10).cuda().eval()
        head.load_state_dict(torch.load(folder / "step_head.pt", weights_only=True, map_location="cuda"))
    return tok, model, head


def stepwise_aux(start, steps, model, head, tok):
    state = start
    trace = []
    for phrase in steps:
        if state < 0:
            trace.append(-1)
            continue
        _, aux_pred = decode([(state, (phrase,))], model, head, tok)[0]
        state = aux_pred
        trace.append(state)
    return state, trace


def dial_symmetry_aux(start, steps, model, head, tok):
    mappings = {}
    for phrase in dict.fromkeys(steps):
        preds = [decode([(x, (phrase,))], model, head, tok)[0][1] for x in range(10)]
        mappings[phrase] = infer_map(preds)["mapping"]
    state = start
    trace = []
    for phrase in steps:
        state = mappings[phrase][state]
        trace.append(state)
    return state, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", default=["swap-0-a", "swap-0-b", "swap-20-a", "swap-20-b"],
                        help="Example IDs from data/swap.jsonl to inspect live.")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    swap_rows = {r["id"]: r for r in read_rows(ROOT / "data/swap.jsonl")}
    selected = [swap_rows[i] for i in args.ids]

    tok_a, model_a, _ = load_model(ROOT / "formal_run_fp16/A", with_head=False)
    tok_b, model_b, head_b = load_model(ROOT / "formal_run_fp16/B", with_head=True)

    print("=== Live FP32 Inference on Seed-354 Checkpoints ===")
    for r in selected:
        prompt = f"Start at {r['start']}. Work modulo 10. " + "; ".join(r["steps"]) + "; Answer:"
        a_whole_lm, _ = decode([(r["start"], tuple(r["steps"]))], model_a, None, tok_a)[0]
        b_whole_lm, b_whole_aux = decode([(r["start"], tuple(r["steps"]))], model_b, head_b, tok_b)[0]
        b_step_aux, step_trace = stepwise_aux(r["start"], r["steps"], model_b, head_b, tok_b)
        b_sym_aux, sym_trace = dial_symmetry_aux(r["start"], r["steps"], model_b, head_b, tok_b)

        print(f"\n[{r['id']}] Gold trajectory: {r['start']} -> {' -> '.join(map(str, r['states']))} (answer={r['answer']})")
        print(f"  Prompt              : {prompt}")
        print(f"  A whole (LM head)   : {a_whole_lm}")
        print(f"  B whole (LM / aux)  : {b_whole_lm} / {b_whole_aux}")
        print(f"  B stepwise (aux)    : {b_step_aux}  (trace: {step_trace})")
        print(f"  B dial-sym (aux)    : {b_sym_aux}  (trace: {sym_trace})")

    summary_path = ROOT / "formal_run_fp16_seeds/summary_3seeds_fp32.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print("\n=== Archived 3-Seed FP32 Summary (2,600 Main Test Programs) ===")
    for name in ("A", "B"):
        m = summary["models"][name]
        print(
            f"  Model {name}: exact={m['all_2600']['exact_rate']['mean']*100:.1f}+/-{m['all_2600']['exact_rate']['std']*100:.1f}% | "
            f"parity={m['all_2600']['parity_rate']['mean']*100:.1f}+/-{m['all_2600']['parity_rate']['std']*100:.1f}% | "
            f"exact|parity={m['all_2600']['exact_given_parity']['mean']*100:.1f}+/-{m['all_2600']['exact_given_parity']['std']*100:.1f}% | "
            f"swap_both={m['swap']['swap_both']['mean']:.1f}/200"
        )


if __name__ == "__main__":
    main()
