"""Rebuild the paired prompts and classify failed formal retrievals."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
from statistics import median
import struct
import sys

from evaluate import extract_code
from prompts import build_prompt, cases, get_tokenizer

CODE_RECORD = re.compile(r"^([^\n]+?)'s locker code is ([0-9]{4})\.$", flags=re.MULTILINE)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-file", type=Path, help="Optional local copy of the team's tokenizer.json")
    args = parser.parse_args()
    if args.tokenizer_file:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.tokenizer_file))
    else:
        tokenizer = get_tokenizer()
    planned = list(cases("formal"))
    writer = csv.writer(sys.stdout)
    writer.writerow(["model", "tokens", "cases", "correct", "distractor", "worked_example",
                     "other_number", "no_leading_number", "median_peak_gib"])
    for model in ("transformer", "mamba"):
        filename = RESULTS / f"formal-{model}.jsonl"
        rows = [json.loads(line) for line in filename.read_text(encoding="utf-8").splitlines()]
        by_id = {r["case_id"]: r for r in rows}
        if len(rows) != len(by_id) or set(by_id) != {p["case_id"] for p in planned}:
            raise ValueError(f"Missing or duplicate cases in {filename}")
        by_length = {}
        for case in planned:
            row = by_id[case["case_id"]]
            ids, gold = build_prompt(tokenizer, case)
            input_hash = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
            completion = tokenizer.decode(row["output_ids"], skip_special_tokens=False)
            prediction = extract_code(completion)
            matches = (input_hash == row["prompt_sha256"] and gold == row["gold"]
                       and completion == row["completion"] and prediction == row["prediction"]
                       and (prediction == gold) == row["correct"])
            if not matches:
                raise ValueError(f"Input or scoring mismatch for {model} {case['case_id']}")
            prompt = tokenizer.decode(ids, skip_special_tokens=False)
            records = CODE_RECORD.findall(prompt)
            example, = {value for name, value in records if name.startswith("Example entry: ")}
            distractors = {value for name, value in records if not name.startswith("Example ")} - {gold}
            if len(distractors) != 2 or len(records) != 5:
                raise ValueError(f"Unexpected records in {case['case_id']}")
            if prediction == gold:
                label = "correct"
            elif prediction is None:
                label = "no_leading_number"
            elif prediction in distractors:
                label = "distractor"
            elif prediction == example:
                label = "worked_example"
            else:
                label = "other_number"
            counts, peaks = by_length.setdefault(case["length"], (Counter(), []))
            counts[label] += 1
            peaks.append(row["peak_allocated_gib"])
        for length, (counts, peaks) in sorted(by_length.items()):
            writer.writerow([model, length, len(peaks), counts["correct"], counts["distractor"],
                             counts["worked_example"], counts["other_number"],
                             counts["no_leading_number"], f"{median(peaks):.5f}"])


if __name__ == "__main__":
    main()
