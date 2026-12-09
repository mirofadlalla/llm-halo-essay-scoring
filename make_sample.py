#!/usr/bin/env python3
"""
make_sample.py -- Freeze the evaluation sample. Run ONCE, BEFORE any LLM call on test essays.

Draws N essays from the official ELLIPSE TEST split, stratified by the human Overall
score (low <=2.5 / mid 3.0-3.5 / high >=4.0), with a fixed seed, then puts them in a
fixed random processing order. Nested subsets are PREFIXES of that order, so if the API
quota runs out we simply stop where we are (see PREREGISTRATION.md, stopping rule):
    A  : first 300   (joint call, fixed criteria order)       -> H1, H3
    B  : first 100   (joint call, shuffled criteria order)    -> exploratory
    R  : first 100   (repeat run of A at temperature 0.7)     -> noise / test-retest
    C  : first  80   (six separate calls, one per criterion)  -> H2
    EV : first  50   (evidence mode: scores + verbatim quotes)-> quote validity
It only reads the human Overall score (for stratification); it never calls an LLM.

Colab:   main([])            # defaults: /content/ELLIPSE-Corpus, writes data/test_sample_ids.json
Local:   python make_sample.py --data-dir path/to/ELLIPSE-Corpus
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

SUBSETS = {"A": 300, "B": 100, "R": 100, "C": 80, "EV": 50}


def ensure_test_csv(data_dir):
    """The authors publish the zip passwords in the repo README (access instructions)."""
    csv = os.path.join(data_dir, "ELLIPSE_Final_github_test.csv")
    if not os.path.exists(csv):
        with zipfile.ZipFile(os.path.join(data_dir, "ELLIPSE_Final_github_test.zip")) as z:
            z.extractall(data_dir, pwd=b"ellipse_test")
    return csv


def ensure_raw_csv(data_dir):
    csv = os.path.join(data_dir, "ellipsis_raw_rater_scores_anon_all_essay.csv")
    if not os.path.exists(csv):
        with zipfile.ZipFile(os.path.join(data_dir, "ellipsis_raw_rater_scores_anon_all_essay.zip")) as z:
            z.extractall(data_dir, pwd=b"ellipse_raw_data")
    return csv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/content/ELLIPSE-Corpus")
    ap.add_argument("--out", default="data/test_sample_ids.json")
    ap.add_argument("--n", type=int, default=SUBSETS["A"])
    ap.add_argument("--seed", type=int, default=42)
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)

    test = pd.read_csv(ensure_test_csv(args.data_dir))
    raw = pd.read_csv(ensure_raw_csv(args.data_dir))
    assert test["text_id_kaggle"].is_unique

    bins = pd.cut(test["Overall"], [0, 2.5, 3.5, 5.0], labels=["low", "mid", "high"])
    exact = bins.value_counts(normalize=True) * args.n
    alloc = np.floor(exact).astype(int)
    for b in (exact - alloc).sort_values(ascending=False).index[: args.n - alloc.sum()]:
        alloc[b] += 1  # largest-remainder rounding so the total is exactly n

    rng = np.random.RandomState(args.seed)
    picked = []
    for b, k in alloc.items():
        pool = test.loc[bins == b, "text_id_kaggle"].values
        picked += list(rng.choice(pool, size=int(k), replace=False))
    rng.shuffle(picked)  # fixed processing order

    assert len(picked) == len(set(picked)) == args.n
    assert set(picked) <= set(raw["text_id_kaggle"]), "some sampled essays have no raw rater scores"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="\n") as f:   # LF on every OS -> same SHA-256 everywhere
        json.dump({"seed": args.seed, "n": args.n, "subsets_are_prefixes_of_order": SUBSETS,
                   "order": [str(i) for i in picked]}, f, indent=1)
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()

    s = test[test["text_id_kaggle"].isin(picked)]
    print(f"Sample: {len(s)} essays from the test split ({len(test)} available), seed {args.seed}")
    print("Strata allocation:", alloc.to_dict())
    print(f"Mean Overall  sample {s['Overall'].mean():.2f}  vs  pool {test['Overall'].mean():.2f}")
    print(f"Mean words    sample {s['num_words'].mean():.0f}  vs  pool {test['num_words'].mean():.0f}")
    print(f"Distinct prompts in sample: {s['prompt'].nunique()}")
    print(f"Saved {args.out}")
    print(f"SHA-256 (paste into PREREGISTRATION.md): {sha}")


if __name__ == "__main__":
    main()
