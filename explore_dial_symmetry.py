"""Infer each instruction's dial transformation from ten frozen-model guesses, without gold labels."""
import json
import random
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from explore_state_reuse import decode
from make_data import key, read_rows
from make_debug_data import make_example, TEMPLATES
from train_debug import ROOT


def infer_map(guesses):
    # Every rotation/reflection is f(x)=a*x+b. Fit (a,b) from predictions alone.
    scores = [(sum((a*x+b)%10==y for x,y in enumerate(guesses)),a,b)
              for a in (1,-1) for b in range(10)]
    scores.sort(key=lambda v:-v[0])  # ties: rotations first, then smaller intercept
    hits,a,b = scores[0]
    return dict(a=a,b=b,votes=hits,runner_up=scores[1][0],
                tied=sum(s[0]==hits for s in scores),mapping=[(a*x+b)%10 for x in range(10)])


def fresh(existing):
    rng = random.Random(5512354)
    result = []
    for n in (8,16,32,64):
        for i in range(200):
            while True:
                start=rng.randrange(10)
                ops=[]
                for _ in range(n):
                    kind=rng.choice(list(TEMPLATES))
                    ops.append((kind,0 if kind=="neg" else rng.randint(1,9)))
                sig=key(start,ops)
                if sig not in existing:
                    existing.add(sig)
                    break
            r=make_example(0,start,ops,rng)
            result.append(dict(r,id=f"fresh-{n}-{i}"))
    return result


def roll(mapping,row):
    state=row["start"]
    for phrase in row["steps"]:
        if state<0:
            break
        state=mapping[phrase][state]
    return state


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("highest")
    splits={s:read_rows(ROOT/"data"/f"{s}.jsonl") for s in ("test","swap","unseen","story")}
    known={key(r["start"],r["operations"]) for s in ("train","valid","test","swap")
           for r in read_rows(ROOT/"data"/f"{s}.jsonl")}
    splits["fresh"]=fresh(known)
    phrases=sorted({phrase for rows in splits.values() for r in rows for phrase in r["steps"]})
    out=ROOT/"state_reuse"
    out.mkdir(exist_ok=True)
    (out/"fresh.jsonl").write_text("".join(json.dumps(r)+"\n" for r in splits["fresh"]),encoding="utf-8")
    summary={}
    with (out/"symmetry_predictions.jsonl").open("w",encoding="utf-8") as file:
        for name in ("A","B"):
            checkpoint=ROOT/"formal_run_fp16"/name
            tok=AutoTokenizer.from_pretrained(checkpoint)
            tok.pad_token=tok.eos_token
            model=AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.float32).cuda().eval()
            head=None
            if name=="B":
                head=torch.nn.Linear(model.config.hidden_size,10).cuda().eval()
                head.load_state_dict(torch.load(checkpoint/"step_head.pt",map_location="cuda",weights_only=True))
                direct=defaultdict(list)
                rows=splits["fresh"]
                for i in range(0,len(rows),8):
                    batch=rows[i:i+8]
                    preds=decode([(r["start"],tuple(r["steps"])) for r in batch],model,head,tok)
                    for r,(pred,_) in zip(batch,preds,strict=True):
                        direct[len(r["steps"])].append(pred==r["answer"])
                        file.write(json.dumps(dict(condition="B_LM",mode="direct",split="fresh",id=r["id"],
                                                   gold=r["answer"],pred=pred))+"\n")
                summary["fresh_B_direct"]={n:dict(correct=sum(v),total=len(v)) for n,v in direct.items()}
            raw=[{},{}]
            for phrase in phrases:
                vals=decode([(x,(phrase,)) for x in range(10)],model,head,tok)
                for r in range(2 if head is not None else 1):
                    raw[r][phrase]=[v[r] for v in vals]
            for channel,guesses in zip(("LM","aux"),raw):
                if not guesses:
                    continue
                condition=name+"_"+channel
                fitted={p:infer_map(v) for p,v in guesses.items()}
                item=dict(phrases={p:dict(guesses=guesses[p],**fitted[p]) for p in phrases},scores={})
                for mode,mapping in (("raw",guesses),("symmetry",{p:fit["mapping"] for p,fit in fitted.items()})):
                    scores={}
                    for split,rows in splits.items():
                        groups=defaultdict(list)
                        for r in rows:
                            pred=roll(mapping,r)
                            ok=pred==r["answer"]
                            file.write(json.dumps(dict(condition=condition,mode=mode,split=split,id=r["id"],
                                                       gold=r["answer"],pred=pred))+"\n")
                            groups["all"].append(ok)
                            if split=="fresh":
                                groups[str(len(r["steps"]))].append(ok)
                            if split=="swap":
                                groups[r["pair_id"]].append(ok)
                        if split=="swap":
                            pair_groups=[pair for k,pair in groups.items() if k!="all"]
                            assert all(len(p)==2 for p in pair_groups)
                            scores["swap_both"]=dict(correct=sum(all(p) for p in pair_groups),total=len(pair_groups))
                        scores[split]={k:dict(correct=sum(v),total=len(v)) for k,v in groups.items()
                                       if k=="all" or split=="fresh"}
                    item["scores"][mode]=scores
                summary[condition]=item
                print(condition,item["scores"]["symmetry"],flush=True)
    (out/"symmetry_results.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
