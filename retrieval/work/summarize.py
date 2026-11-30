"""Summarize the paired formal cases and plot two exact-match heatmaps."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prompts import cases


def read_rows(path, model, expected):
    indexed = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            case_id = row["case_id"]
            if row["model"] != model or case_id in indexed or case_id not in expected:
                raise ValueError(f"{path}: unexpected model, duplicate or unknown case {case_id}")
            case = expected[case_id]
            if any(row[key] != case[key] for key in ("length", "depth", "seed")):
                raise ValueError(f"{path}: incorrect condition for {case_id}")
            if type(row["correct"]) is not bool:
                raise ValueError(f"{path}: invalid score for {case_id}")
            indexed[case_id] = row
    if indexed.keys() != expected.keys():
        raise ValueError(f"{path}: missing {len(expected.keys() - indexed.keys())} cases")
    return indexed


def main():
    out = Path(__file__).resolve().parents[1] / "results"
    expected = {c["case_id"]: c for c in cases("formal")}
    labels = {"mamba": "Mamba-2", "transformer": "Transformer++"}
    data = {m: read_rows(out / f"formal-{m}.jsonl", m, expected) for m in labels}
    for key in expected:
        rows = [data[m][key] for m in labels]
        if any(rows[0][f] != rows[1][f] for f in ("gold", "prompt_sha256")):
            raise ValueError(f"Different input or answer for the same case: {key}")
    lengths = sorted({c["length"] for c in expected.values()})
    depths = sorted({c["depth"] for c in expected.values()})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    with (out / "retrieval-summary.csv").open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["model", "input_tokens", "target_depth_pct", "correct", "total", "accuracy"])
        for ax, (model, label) in zip(axes, labels.items()):
            grid = []
            for i, length in enumerate(lengths):
                values = []
                for j, depth in enumerate(depths):
                    records = [r for r in data[model].values()
                               if r["length"] == length and r["depth"] == depth]
                    count = sum(r["correct"] for r in records)
                    rate = count / len(records)
                    writer.writerow([label, length, depth, count, len(records), rate])
                    values.append(rate)
                    ax.text(j, i, f"{count}/{len(records)}", ha="center", va="center",
                            color="white" if rate > 0.55 else "#171d22", fontsize=13)
                grid.append(values)
            im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
            ax.set(xticks=range(len(depths)), xticklabels=[f"{d}%" for d in depths],
                   yticks=range(len(lengths)), yticklabels=[f"{n:,}" for n in lengths],
                   title=label, xlabel="Target position in prompt")
    axes[0].set_ylabel("Input tokens")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Exact-match accuracy")
    fig.savefig(out / "retrieval-accuracy.png", dpi=200)
    plt.close(fig)
    print("Wrote", out / "retrieval-summary.csv", "and", out / "retrieval-accuracy.png")


if __name__ == "__main__":
    main()
