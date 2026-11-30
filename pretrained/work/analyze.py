"""Summarize paired trials by book and validate provenance before reporting."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median, quantiles

FIELDS = ("t1_s", "t16_s", "t64_s", "decode_tps", "overall_tps", "peak_bytes", "extra_bytes", "cache_bytes")
KINDS = ("mamba", "transformer")
LENGTHS = (1024, 4096, 8192)


def summarize(rows, inputs, env):
    entries = {}
    books = {s["book"]: s for s in inputs["samples"] if s["role"] == "measure"}
    seen = set()
    for row in rows:
        kind, length, book, repeat = (row[k] for k in ("kind","n","book","rep"))
        key = (kind,length,book,repeat)
        if key in seen or kind not in KINDS or length not in LENGTHS or repeat not in range(5):
            raise ValueError(f"Unexpected trial {key}")
        seen.add(key)
        expected_repo = {"mamba":"state-spaces/mamba2-2.7b","transformer":"state-spaces/transformerpp-2.7b"}[kind]
        if (row["gpu_uuid"] != env["gpu_uuid"] or row["repo"] != expected_repo
                or row["revision"] != inputs["revisions"][expected_repo]
                or row["input_sha"] != books[book]["hashes"][str(length)]
                or row["output_tokens"] != 64 or not 0 < row["t1_s"] < row["t16_s"] < row["t64_s"]
                or row["peak_bytes"] < row["baseline_bytes"]):
            raise ValueError(f"Invalid trial {key}")
        entries.setdefault((kind,length,book),[]).append(row)
    med = {key:{f:median(r[f] for r in trials) for f in FIELDS}
           for key,trials in entries.items() if len(trials)==5}
    summary, ratios = [], []
    for length in LENGTHS:
        matched = [book for book in books if all((kind,length,book) in med for kind in KINDS)]
        if not matched:
            continue
        for kind in KINDS:
            for field in FIELDS:
                values = [med[kind,length,book][field] for book in matched]
                q1,q3 = quantiles(values,n=4,method="inclusive")[::2] if len(values)>1 else (values[0],values[0])
                summary.append(dict(kind=kind,n=length,metric=field,books=len(values),
                                    median=median(values),q1=q1,q3=q3))
        for field in FIELDS:
            values=[med["mamba",length,b][field]/med["transformer",length,b][field] for b in matched
                    if med["transformer",length,b][field] != 0]
            if values:
                ratios.append(dict(n=length,metric=field,books=len(values),mamba_over_transformer=median(values)))
    return summary,ratios


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--inputs", type=Path, required=True)
    args=p.parse_args()
    results=args.out
    env=json.loads((results/"environment.json").read_text())
    inputs=json.loads(args.inputs.read_text())
    paths=[p for p in results.glob("trial-*.json") if not p.name.endswith(".error.json")]
    rows=[json.loads(p.read_text()) for p in paths]
    summary,ratios=summarize(rows, inputs, env)
    for name, data in [("summary.csv",summary),("paired-ratios.csv",ratios)]:
        if data:
            with (results/name).open("w",newline="") as f:
                w=csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print(f"{len(rows)} successful trials, {len(summary)} matched metric rows")
    if len(rows)!=300:
        print("Partial results. Check successful paired book counts before interpreting.")


if __name__=="__main__":
    main()
