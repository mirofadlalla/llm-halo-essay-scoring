#!/usr/bin/env python3
"""
make_offsets.py -- per-criterion bias offsets, estimated on the DEV pilot only (train split).

offset_c = mean(human_c - llm_c) over the dev essays. The model under-scores (pilot bias about -1.3),
so for the bias-corrected QWK/MAE reported next to the raw ones (PREREGISTRATION.md, section 4) we use
    corrected_c = clip(llm_c + offset_c, 1, 5), rounded to the nearest 0.5.
The offsets never use test essays. Rank-based measures (Spearman, halo index) do not need them.

Input : dev_<model>.csv written by dev_pilot.py (columns <Criterion>_llm and <Criterion>_hum)
Output: results/pilot/offsets.json

Usage:  python make_offsets.py --dev-csv results/pilot/dev_qwen_qwen3.8-27b.csv
"""
import argparse
import json
import os
import sys

import pandas as pd

CRITERIA = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-csv", default="results/pilot/dev_qwen_qwen3.8-27b.csv")
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--out", default="results/pilot/offsets.json")
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)

    d = pd.read_csv(args.dev_csv)
    diff = {c: d[c + "_hum"] - d[c + "_llm"] for c in CRITERIA}
    out = {
        "model": args.model,
        "source": os.path.basename(args.dev_csv),
        "n_dev_essays": int(len(d)),
        "definition": "offset = mean(human - llm) per criterion, dev set only; corrected = clip(llm + offset, 1, 5)",
        "offsets": {c: round(float(diff[c].mean()), 3) for c in CRITERIA},
        "se": {c: round(float(diff[c].std(ddof=1) / len(d) ** 0.5), 3) for c in CRITERIA},
        "mean_offset": round(float(sum(diff[c].mean() for c in CRITERIA) / len(CRITERIA)), 3),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()