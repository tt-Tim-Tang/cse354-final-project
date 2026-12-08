"""Train a small text-to-state updater and compose its own predictions on complete programs."""
import json
import random
from collections import Counter

import torch
from torch import nn

from make_data import key, read_rows
from train_debug import ROOT


class StepExecutor(nn.Module):
    def __init__(self, n_words):
        super().__init__()
        self.word = nn.Embedding(n_words,32,padding_idx=0)
        self.state = nn.Embedding(10,32)
        self.update = nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,10))

    def forward(self,state,words):
        return self.update(torch.cat((self.state(state),self.word(words).sum(1)),1))


def main():
    torch.set_num_threads(2)
    out = ROOT/"state_reuse"
    train = read_rows(ROOT/"data/train.jsonl")
    splits = {s:read_rows(ROOT/"data"/f"{s}.jsonl") for s in ("test","swap","unseen","story")}
    splits["fresh"] = read_rows(out/"fresh.jsonl")
    counts = Counter()
    canonical = {}
    for row in train:
        for state, phrase, op, target in zip([row["start"]]+row["states"][:-1],row["steps"],
                                             row["operations"],row["states"],strict=True):
            counts[state,phrase,target] += 1
            canonical[state,phrase,target] = key(state,[op])
    rng = random.Random(35451)
    held = set()
    for state in range(10):
        choices = sorted({v for v in canonical.values() if v[0]==state},key=str)
        held.update(rng.sample(choices,2))
    vocab = {w:i+2 for i,w in enumerate(sorted({w for _,s,_ in counts for w in s.split()}))}
    phrases = sorted({p for r in train for p in r["steps"]} |
                     {p for rows in splits.values() for r in rows for p in r["steps"]})
    width = max(len(s.split()) for s in phrases)
    texts = torch.tensor([[vocab.get(w,1) for w in s.split()]+[0]*(width-len(s.split())) for s in phrases])
    idx = {phrase:i for i,phrase in enumerate(phrases)}
    results = []
    for omit in (False,True):
        keys = sorted(k for k in counts if not omit or canonical[k] not in held)
        start = torch.tensor([s for s,_,_ in keys])
        labels = torch.tensor([t for _,_,t in keys])
        words = texts[[idx[p] for _,p,_ in keys]]
        freq = torch.tensor([counts[k] for k in keys],dtype=torch.float32)
        for seed in (354,355,356):
            torch.manual_seed(seed)
            model = StepExecutor(len(vocab)+2)
            # Unknown words and padding have no trained semantic evidence.
            with torch.no_grad():
                model.word.weight[1].zero_()
            opt = torch.optim.Adam(model.parameters(),lr=0.004)
            for epoch in range(1000):
                logits = model(start,words)
                loss = (nn.functional.cross_entropy(logits,labels,reduction="none")*freq).sum()/freq.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                mapping = model(torch.arange(10).repeat(len(phrases)),
                                texts.repeat_interleave(10,dim=0)).argmax(1).view(-1,10).tolist()
            scores = {}
            for split,rows in splits.items():
                hits=[]
                for r in rows:
                    state=r["start"]
                    for phrase in r["steps"]:
                        state=mapping[idx[phrase]][state]
                    hits.append(state==r["answer"])
                scores[split] = dict(correct=sum(hits),total=len(hits))
                if split=="swap":
                    assert all(rows[i]["pair_id"]==rows[i+1]["pair_id"] for i in range(0,len(hits),2))
                    scores["swap_both"]=dict(correct=sum(a and b for a,b in zip(hits[::2],hits[1::2])),total=len(hits)//2)
                if split=="fresh":
                    scores["fresh64"]=dict(correct=sum(h for h,r in zip(hits,rows) if len(r["steps"])==64),
                                           total=sum(len(r["steps"])==64 for r in rows))
            split_keys = [k for k in counts if canonical[k] in held]
            entry = dict(seed=seed,omitted=omit,training_keys=len(keys),parameters=sum(p.numel() for p in model.parameters()),
                         train_key_correct=sum(mapping[idx[p]][s]==t for s,p,t in keys),
                         designated_keys=dict(correct=sum(mapping[idx[p]][s]==t for s,p,t in split_keys),total=len(split_keys)),
                         scores=scores)
            results.append(entry)
            print(entry,flush=True)
    (out/"executor_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
