"""Plot book-level medians and interquartile ranges from analyze.py output."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
args = parser.parse_args()
with (args.out/"summary.csv").open() as source:
    data = {(row["kind"], int(row["n"]), row["metric"]): row for row in csv.DictReader(source)}
fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharey=True)
for ax,n in zip(axes,(1024,4096,8192)):
    for kind,label,color in (("mamba","Mamba-2","#ad5034"),("transformer","Transformer++","#206896")):
        values=[data[kind,n,field] for field in ("t1_s","t16_s","t64_s")]
        median=[float(v["median"]) for v in values]
        err=[[m-float(v["q1"]) for m,v in zip(median,values)],
             [float(v["q3"])-m for m,v in zip(median,values)]]
        ax.errorbar([1,16,64],median,yerr=err,label=label,color=color,marker="o",capsize=3)
    ax.set(title=f"{n:,} input tokens",xticks=[1,16,64],xlabel="Output tokens ready")
    ax.grid(axis="y",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Cumulative latency (seconds)")
axes[0].set_ylim(bottom=0)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
fig.tight_layout(rect=(0,0,1,.88))
fig.savefig(args.out/"latency-milestones.png",dpi=200,bbox_inches="tight")
