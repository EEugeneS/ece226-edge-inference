"""Render the four measured metrics for the ACL paper."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

work = Path(__file__).resolve().parent
root = work.parents[1]
paths = root / "results"
models = [
    ("GQA / efficient SDPA", "#167669", "o", "llama_bounded.json"),
    ("Mamba-2 / compact SSD", "#A4482A", "s", "mamba2_compact.json"),
]
metrics = [
    ("ttft_ms", "Warm time to first token", "Seconds", 1e-3),
    ("decode_tok_s", "Decode throughput", "Tokens/s", 1),
    ("cache_mib", "Persistent context state", "MiB", 1),
    ("peak_allocated_mib", "Peak CUDA allocation", "GiB", 1 / 1024),
]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.15), layout="constrained")
for ax, (key, title, unit, scale) in zip(axes.flat, metrics):
    for name, color, marker, file in models:
        rows = json.loads((paths / file).read_text(encoding="utf-8"))["results"]
        x = [run["input_tokens"] / 1024 for run in rows]
        p50 = [run["median"][key] * scale for run in rows]
        lo = [min(t[key] for t in run["trials"]) * scale for run in rows]
        hi = [max(t[key] for t in run["trials"]) * scale for run in rows]
        ax.errorbar(x, p50, yerr=[[n - low for n, low in zip(p50, lo)],
                                [high - n for n, high in zip(p50, hi)]],
                    color=color, marker=marker, lw=1.6, markersize=4.1, capsize=2.7)
    ax.set_title(title, loc="left", fontsize=10.4, fontweight="bold")
    ax.set_ylabel(unit, fontsize=8.7)
    ax.set_xticks([1, 4, 8], ["1K", "4K", "8K"])
    ax.tick_params(labelsize=8.5)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#d8e3de", alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
handles = [Line2D([0], [0], color=c, marker=m, lw=1.6, label=label)
           for label, c, m, _ in models]
fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
fig.savefig(work / "local_metrics.pdf", bbox_inches="tight")
plt.close(fig)
