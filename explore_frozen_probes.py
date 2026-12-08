"""Fit matched ridge probes on fresh prompts, evaluate on independent complete programs."""
import json
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from make_data import key, read_rows
from make_debug_data import TEMPLATES, make_example
from train_debug import ROOT

LAYERS = (0,3,6,9,12)
MODULI = (2,5,10)


def design():
    rng = random.Random(512354)
    excluded = {key(r["start"],r["operations"]) for split in ("train","valid","test","swap")
                for r in read_rows(ROOT/"data"/f"{split}.jsonl")}
    def draw(n):
        while True:
            start = rng.randrange(10)
            ops = []
            for _ in range(n):
                op = rng.choice(list(TEMPLATES))
                ops.append((op,0 if op=="neg" else rng.randint(1,9)))
            signature = key(start,ops)
            if signature not in excluded:
                excluded.add(signature)
                return make_example(0,start,ops,rng)
    train = [draw(4+i%5) for i in range(4000)]
    test = [draw(n) for n in (4,8,12,16) for _ in range(200)]
    # Sample one non-final position from each training question. Compare fixed positions on test.
    fit_positions = [[rng.randrange(len(r["states"])-1)] for r in train]
    test_positions = [list(range(len(r["states"]))) for r in test]
    return train,test,fit_positions,test_positions


@torch.inference_mode()
def features(model,tok,rows,positions):
    features_by_layer = {l:[] for l in LAYERS}
    for k in range(0,len(rows),16):
        batch = rows[k:k+16]
        prompts = [f"Start at {r['start']}. Work modulo 10. "+"; ".join(r["steps"])+"; Answer:" for r in batch]
        tokens = tok(prompts, padding=True, add_special_tokens=False, return_offsets_mapping=True,return_tensors="pt")
        which,where = [],[]
        for j,(text,spans,pos) in enumerate(zip(prompts,tokens.pop("offset_mapping").tolist(),positions[k:k+16])):
            ends = {e:i for i,(_,e) in enumerate(spans) if e}
            semis = [ends[i+1] for i,c in enumerate(text) if c==";"]
            which.extend([j]*len(pos))
            where.extend(semis[p] for p in pos)
        hs = model.gpt_neox(**tokens.to("cuda"),use_cache=False,output_hidden_states=True).hidden_states
        for layer in LAYERS:
            features_by_layer[layer].append(hs[layer][which,where].cpu())
    return {k:torch.cat(v) for k,v in features_by_layer.items()}


def main():
    torch.set_float32_matmul_precision("highest")
    train,test,fit_pos,test_pos = design()
    y = torch.tensor([r["states"][p[0]] for r,p in zip(train,fit_pos)])
    target = torch.tensor([s for r in test for s in r["states"]])
    steps = torch.tensor([i+1 for r in test for i in range(len(r["states"]))])
    encoded_y = torch.cat([F.one_hot(y%m,m) for m in MODULI],1).double().cuda()
    out = ROOT/"state_reuse"
    out.mkdir(exist_ok=True)
    result = {}
    for name,folder in (("Base",ROOT/"pythia-160m"),("A",ROOT/"formal_run_fp16/A"),("B",ROOT/"formal_run_fp16/B")):
        model = AutoModelForCausalLM.from_pretrained(folder,dtype=torch.float32).cuda().eval()
        tok = AutoTokenizer.from_pretrained(folder)
        tok.pad_token=tok.eos_token
        fit = features(model,tok,train,fit_pos)
        test_x = features(model,tok,test,test_pos)
        per_layer = {}
        for layer in LAYERS:
            x = fit[layer].double().cuda()
            mean = x.mean(0)
            scale = x.std(0).clamp_min(1e-5)
            x = (x-mean)/scale
            y_mean = encoded_y.mean(0)
            cov = x.T@x
            cov.diagonal().add_(0.01*len(x))
            weights = torch.linalg.solve(cov,x.T@(encoded_y-y_mean))
            logits = ((test_x[layer].double().cuda()-mean)/scale)@weights+y_mean
            per_layer[layer] = {}
            for m,values in zip(MODULI,logits.cpu().split(MODULI,1)):
                correct = values.argmax(1)==target%m
                per_layer[layer][m] = {p:dict(correct=int(correct[steps==p].sum()),total=int((steps==p).sum()))
                                       for p in range(1,17)}
        result[name] = per_layer
        print(name,"probes complete",flush=True)
        del fit,test_x,model
    (out/"probe_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
