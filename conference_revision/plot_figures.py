"""Rebuild paper figures from archived predictions. Run with Python, NumPy and Matplotlib."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SEEDS = (354, 355, 356)
COLORS = {"A": "#345b82", "B": "#aa4d18", "Base": "#696f75"}
MARKERS = {"A": "s", "B": "o", "Base": "^"}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": .7, "legend.frameon": False})


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    fig.savefig(OUT / (name + ".png"), dpi=320)
    plt.close(fig)


def parity_accuracy(rows):
    correct = 0
    for row in rows:
        digit = row["emitted"].strip()
        correct += digit.isdigit() and (int(digit) - row["answer"]) % 2 == 0
    return 100 * correct / len(rows)


def main():
    base = ROOT / "formal_run_fp16_seeds"
    seeds = [load(base / f"seed_{s}/metrics_fp32.json") for s in SEEDS]
    lengths = np.arange(4, 17)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
    for ax, metric, letter, title, chance, ylim in zip(
            axes, ("exact_rate","parity_rate","exact_given_parity"), "abc",
            ("Exact digit","Correct parity","Exact given parity"), (10,50,20), ((0,34),(32,104),(0,42))):
        ax.axvspan(3.5,8.5,color="#eeeeeb",zorder=0)
        ax.axhline(chance,color="#666666",ls=":",lw=1)
        for name in "AB":
            values = 100*np.array([[s[name]["by_length"][str(n)][metric] for n in lengths] for s in seeds])
            ax.fill_between(lengths,values.min(0),values.max(0),color=COLORS[name],alpha=.14,lw=0)
            ax.plot(lengths,values.mean(0),color=COLORS[name],marker=MARKERS[name],ms=3,lw=1.55,label=name)
        ax.set(xlabel="Operations",xticks=[4,8,12,16],xlim=(3.5,16.5),ylim=ylim)
        ax.set_title(f"({letter})  {title}",loc="left",fontsize=9,fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(ncol=2,loc="upper right",handlelength=1.25,columnspacing=.8)
    save(fig,"fig1_length")

    fig, axes = plt.subplots(1,2,figsize=(7.2,2.8),layout="constrained")
    for ax,title,ticks in zip(axes,("(a)  Order swaps","(b)  Matched wording changes"),
                             (["Both digits\ncorrect","Both parities\ncorrect","Same digit\nemitted"],["Original","Unseen\nphrasing","Dial\nstory"])):
        ax.set_title(title,loc="left",fontsize=9,fontweight="bold")
        ax.set_xticks(range(3),ticks)
        ax.set_xlim(-.48,2.48)
        ax.grid(axis="y",alpha=.18)
    for j,name in enumerate("AB"):
        swap = [[100*s[name]["swap"][k] / 200 for k in ("swap_both","swap_both_parity","swap_same_pred")] for s in seeds]
        forms = []
        for seed in SEEDS:
            rows = [json.loads(x) for x in (base / f"seed_{seed}"/name/"test_predictions_fp32.jsonl").read_text().splitlines()]
            matched = {r["source_id"] for r in rows if r["split"]=="story"}
            assert len(matched)==200 and matched=={r["source_id"] for r in rows if r["split"]=="unseen"}
            forms.append([
                parity_accuracy([r for r in rows if r["id"] in matched]),
                parity_accuracy([r for r in rows if r["split"] == "unseen"]),
                parity_accuracy([r for r in rows if r["split"] == "story"]),
            ])
        for ax,vals in zip(axes,(swap,forms)):
            x=np.arange(3)+(j-.5)*.28
            for i,v in enumerate(vals):
                ax.scatter(x+(i-1)*.035,v,s=16,marker=MARKERS[name],color=COLORS[name],alpha=.75)
            avg=np.mean(vals,axis=0)
            ax.hlines(avg,x-.105,x+.105,color=COLORS[name],lw=2,label=name,zorder=4)
    axes[0].set(ylabel="Pairs (%)",ylim=(-4,101))
    axes[1].set(ylabel="Parity accuracy (%)",ylim=(0,104),yticks=range(0,101,20))
    axes[1].legend(ncol=2,loc="upper right",handlelength=1)
    save(fig,"fig2_controls")

    probes=load(ROOT/"state_reuse/probe_results.json")
    scores=load(ROOT/"state_reuse/results.json")["conditions"]
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.65),layout="constrained",gridspec_kw={"width_ratios":[1,1.45]})
    for name in ("Base","A","B"):
        layers=[0,3,6,9,12]
        v=[probes[name][str(l)]["2"]["8"] for l in layers]
        axes[0].plot(layers,[100*r["correct"]/r["total"] for r in v],color=COLORS[name],
                     marker=MARKERS[name],ms=4,lw=1.5,label=name)
    axes[0].axhline(50,color="gray",ls=":",lw=1)
    axes[0].set(xticks=layers,xlabel="Layer",ylabel="Correct parity (%)",ylim=(35,102))
    axes[0].legend(ncol=3,loc="upper left",fontsize=7,handlelength=.8,columnspacing=.7)
    axes[0].set_title("(a)  Frozen probes at step eight",loc="left",fontsize=9,fontweight="bold")
    modes=["B_LM_16","B_aux_16","B_LM_1","B_aux_1"]
    counts=[sum(scores[m][g]["exact"] for g in ("4-8","9-12","13-16")) for m in modes]
    ax=axes[1]
    for i,c in enumerate(counts):
        pct=c/26
        ax.barh(i,pct,color=("#91979b" if i<2 else COLORS["B"]),height=.55)
        ax.text(pct+.5,i,f"{pct:.1f}",va="center",fontsize=8)
    ax.set(yticks=range(4),yticklabels=["Whole · answer","Whole · auxiliary","Stepwise · answer","Stepwise · auxiliary"],
           xlabel="Exact digit (%)",xlim=(0,34));ax.invert_yaxis()
    ax.set_title("(b)  Readout × inference protocol",loc="left",fontsize=9,fontweight="bold")
    save(fig,"fig3_readout")


if __name__=="__main__":
    main()
