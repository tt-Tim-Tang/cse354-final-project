"""Compare terminal readouts and closed-loop chunking of frozen models on identical questions."""
import json
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from make_data import read_rows
from train_debug import ROOT


@torch.inference_mode()
def decode(keys, model, head, tokenizer):
    prompts = [f"Start at {start}. Work modulo 10. " + "; ".join(steps) + "; Answer:"
               for start, steps in keys]
    tokens = tokenizer(prompts, padding=True, return_offsets_mapping=True, return_tensors="pt",
                       add_special_tokens=False)
    offsets = tokens.pop("offset_mapping")
    boundary = [next(i for i, (_, end) in enumerate(spans) if end == prompt.rindex(";") + 1)
                for prompt, spans in zip(prompts, offsets.tolist())]
    tokens = tokens.to("cuda")
    hidden = model.gpt_neox(**tokens, use_cache=False).last_hidden_state
    idx = torch.arange(len(keys), device=hidden.device)
    logits = model.embed_out(hidden[idx, tokens.attention_mask.sum(1)-1])
    emitted = [tokenizer.decode([t]).strip() for t in logits.argmax(1).tolist()]
    lm = [int(s) if s in "0123456789" and len(s)==1 else -1 for s in emitted]
    aux = head(hidden[idx, boundary]).argmax(1).tolist() if head is not None else [None]*len(keys)
    return list(zip(lm, aux))


def rollout(rows, chunk, readout, cache, predict):
    current = [r["start"] for r in rows]
    for j in range(0, max(len(r["steps"]) for r in rows), chunk):
        queries = [(i, (current[i], tuple(r["steps"][j:j+chunk]))) for i,r in enumerate(rows)
                   if j<len(r["steps"]) and current[i]>=0]
        new = list(dict.fromkeys(k for _,k in queries if k not in cache))
        for n in range(0,len(new),16):
            batch = new[n:n+16]
            cache.update(zip(batch,predict(batch),strict=True))
        for i,k in queries:
            current[i] = cache[k][readout]
    return current


def summarize(records):
    groups = {"4-8": (4,8), "9-12": (9,12), "13-16": (13,16)}
    output = {}
    for label,(low,high) in groups.items():
        subset = [r for r in records if not r["pair_id"] and low<=r["length"]<=high]
        output[label] = dict(total=len(subset),exact=sum(r["pred"]==r["gold"] for r in subset),
                             parity=sum(r["pred"]>=0 and (r["pred"]-r["gold"])%2==0 for r in subset),
                             mod5=sum(r["pred"]>=0 and (r["pred"]-r["gold"])%5==0 for r in subset))
    pairs = defaultdict(list)
    for r in records:
        if r["pair_id"]:
            pairs[r["pair_id"]].append(r)
    assert all(len(p)==2 and p[0]["gold"]!=p[1]["gold"] for p in pairs.values())
    output["swap"] = dict(total=len(pairs),both=sum(all(r["pred"]==r["gold"] for r in p) for p in pairs.values()),
                          different=sum(p[0]["pred"]!=p[1]["pred"] for p in pairs.values()))
    return output


def main():
    torch.set_float32_matmul_precision("highest")
    out = ROOT / "state_reuse"
    out.mkdir(exist_ok=True)
    train = read_rows(ROOT/"data/train.jsonl")
    rows = read_rows(ROOT/"data/test.jsonl")+read_rows(ROOT/"data/swap.jsonl")
    transitions = defaultdict(Counter)
    for r in train:
        for start, phrase, end in zip([r["start"]]+r["states"][:-1],r["steps"],r["states"], strict=True):
            transitions[start,phrase][end] += 1
    assert all(len(c)==1 for c in transitions.values())
    table = {k:next(iter(c)) for k,c in transitions.items()}
    summary = dict(train_keys=len(table),train_transitions=sum(c.total() for c in transitions.values()),conditions={})
    with (out/"predictions.jsonl").open("w",encoding="utf-8") as f:
        def save(condition, values):
            records = [dict(id=r["id"],condition=condition,length=len(r["steps"]),pair_id=r["pair_id"],
                            gold=r["answer"],pred=v) for r,v in zip(rows,values,strict=True)]
            for r in records:
                f.write(json.dumps(r)+"\n")
            summary["conditions"][condition] = summarize(records)
            print(condition,summary["conditions"][condition],flush=True)

        values = []
        for r in rows:
            state = r["start"]
            for phrase in r["steps"]:
                state = table.get((state,phrase),-1)
            values.append(state)
        save("train_lookup",values)
        for name in ("A","B"):
            folder = ROOT/"formal_run_fp16"/name
            tokenizer = AutoTokenizer.from_pretrained(folder)
            tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(folder,dtype=torch.float32).cuda().eval()
            head = None
            if name=="B":
                head = torch.nn.Linear(model.config.hidden_size,10).cuda().eval()
                head.load_state_dict(torch.load(folder/"step_head.pt",weights_only=True,map_location="cuda"))
            cache = {}
            def predict(keys):
                return decode(keys,model,head,tokenizer)
            for chunk in (16,1,2,4):
                for h,label in ([(0,"LM"),(1,"aux")] if head is not None else [(0,"LM")]):
                    save(f"{name}_{label}_{chunk}",rollout(rows,chunk,h,cache,predict))
            if head is not None:
                single_keys = sorted((start,(phrase,)) for start,phrase in table)
                single = rollout([dict(start=s,steps=p) for s,p in single_keys],1,1,cache,predict)
                summary["B_aux_one_step_table"] = dict(total=len(single),exact=sum(
                    pred==table[s,p[0]] for pred,(s,p) in zip(single,single_keys)))
    (out/"results.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
