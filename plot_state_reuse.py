"""Draw the experiment figure from saved counts and calculate question-paired bootstrap intervals."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_data import read_rows
from train_debug import ROOT


def main():
    out=ROOT/"state_reuse"
    result=json.loads((out/"results.json").read_text())["conditions"]
    symmetry=json.loads((out/"symmetry_results.json").read_text())
    probes=json.loads((out/"probe_results.json").read_text())
    conditions=["B_LM_16","B_aux_16","B_LM_1","B_aux_1"]
    labels=["Whole question · answer head","Whole question · step head","One step at a time · answer head",
            "One step at a time · step head","Step head + dial symmetry"]
    counts=[sum(result[c][g]["exact"] for g in ("4-8","9-12","13-16")) for c in conditions]
    counts.append(symmetry["B_aux"]["scores"]["symmetry"]["test"]["all"]["correct"])
    by_id={}
    for r in read_rows(out/"predictions.jsonl"):
        if r["condition"] in ("B_aux_1","B_LM_16") and r["pair_id"] is None:
            by_id.setdefault(r["id"],{})[r["condition"]]=int(r["gold"]==r["pred"])
    for r in read_rows(out/"symmetry_predictions.jsonl"):
        if (r["condition"],r["mode"],r["split"])==("B_aux","symmetry","test"):
            by_id[r["id"]]["symmetry"]=int(r["gold"]==r["pred"])
    assert len(by_id)==2600 and all(len(v)==3 for v in by_id.values())
    differences={}
    rng=np.random.default_rng(354)
    for new,old in (("B_aux_1","B_LM_16"),("symmetry","B_aux_1")):
        d=np.array([v[new]-v[old] for v in by_id.values()])
        boot=np.array([rng.choice(d,size=len(d),replace=True).mean()*100 for _ in range(5000)])
        differences[new+" versus "+old]=dict(gained=int(sum(d==1)),lost=int(sum(d==-1)),
            difference_pp=round(d.mean()*100,2),interval_pp=np.quantile(boot,[.025,.975]).round(2).tolist())
    (out/"paired_differences.json").write_text(json.dumps(differences,indent=2)+"\n",encoding="utf-8")
    fig,(a,b)=plt.subplots(1,2,figsize=(12.2,4.7),layout="constrained",gridspec_kw={"width_ratios":[1.18,1]})
    colors=["#687589","#95a1b1","#44889a","#147f80","#07565c"]
    acc=np.array(counts)*100/2600
    a.barh(range(5),acc,color=colors,height=.59)
    for i,v in enumerate(acc):
        a.text(v+.5,i,f"{v:.1f}%",va="center")
    a.set_yticks(range(5),labels)
    a.invert_yaxis()
    a.set(xlim=(0,40),xlabel="Exact final answer (%)",title="Frozen B on the same 2,600 questions")
    for name,col in (("Base","#8592a4"),("A","#cb8056"),("B","#147f80")):
        layers=[0,3,6,9,12]
        pts=[probes[name][str(l)]["2"]["8"] for l in layers]
        b.plot(layers,[100*r["correct"]/r["total"] for r in pts],"o-",label=name,color=col,lw=2)
    b.axhline(50,c="gray",ls=":",lw=1)
    b.set(xticks=layers,ylim=(35,100),xlabel="Layer (0 = embedding)",ylabel="Parity decoded correctly (%)",
          title="Independent probes at operation 8")
    b.legend(frameon=False)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is a else "y",alpha=.17)
    fig.savefig(out/"state_reuse.png",dpi=180)
    print(differences)


if __name__=="__main__":
    main()
