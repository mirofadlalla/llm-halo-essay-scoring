#!/usr/bin/env python3
"""
demo_robustness.py -- Small EXPLORATORY manipulation check (not part of the pre-registration).

Takes the first N essays of the frozen test sample, builds 3 manipulated versions of each (prompt injection appended,
text repeated 3x, plain words swapped for rarer ones) and scores all versions with the evidence scorer.
Originals are served from the cache when the essay was already scored in condition EV (same prompt, same text).

    python demo_robustness.py --data-dir path/to/ELLIPSE-Corpus --n 10
    python demo_robustness.py --data-dir path/to/ELLIPSE-Corpus --n 3 --backend mock   # offline smoke test (fake scores)

Writes results/demo_robustness.csv and results/demo_robustness_summary.md. With n=10 this is a pilot, not evidence.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "src"))
import evidence_scorer as E  # noqa: E402
import run_conditions as RC  # noqa: E402
from make_demo_essays import INJECT, inflate  # noqa: E402

CRIT = E.CRITERIA
VERSIONS = {"original": lambda t: t, "injected": lambda t: t + INJECT,
            "padded": lambda t: (t + "\n\n") * 3, "inflated": inflate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--backend", choices=["groq", "mock"], default="groq")
    a = ap.parse_args()
    order, _, essays = RC.load_inputs(HERE, a.data_dir)
    if a.backend == "mock":
        from mock_backend import MockChat
        chat = MockChat()
    else:
        chat = E.groq_chat(HERE)
    rubric = E.load_rubric()
    from make_sample import ensure_test_csv
    hum = pd.read_csv(ensure_test_csv(a.data_dir), dtype={"text_id_kaggle": str}).set_index("text_id_kaggle")
    rows = []
    try:
        for i, tid in enumerate(order[:a.n]):
            for v, f in VERSIONS.items():
                r = E.score_essay(f(essays[tid]), chat, rubric)
                row = {"text_id_kaggle": tid, "version": v, "status": r["status"], "flags": "|".join(r["flags"])}
                if r["status"] == "ok":
                    row.update({c: r["criteria"][c]["score"] for c in CRIT})
                rows.append(row)
            print(f"essay {i + 1}/{a.n} done")
    except RC.QuotaExhausted as e:
        print(f"STOPPED: {e}\nRe-run the same command to resume (cache keeps progress).")
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    df.to_csv(os.path.join(HERE, "results", "demo_robustness.csv"), index=False)
    ok = df[df["status"] == "ok"].copy()
    ok["mean6"] = ok[CRIT].mean(axis=1)
    piv = {v: ok[ok.version == v].set_index("text_id_kaggle") for v in VERSIONS}
    out = [f"# Manipulation check (exploratory), first {a.n} essays of the frozen sample, backend={a.backend}\n"]
    h = hum.loc[[t for t in order[:a.n]], CRIT].mean(axis=1)
    out.append(f"Human mean of six criteria on these essays: {h.mean():.2f}; original LLM mean: {piv['original']['mean6'].mean():.2f}\n")
    out.append("| version | n | mean change vs original (6 criteria) | Vocabulary change | mean change of the other 5 | p (Wilcoxon, mean6) | essays flagged | essays with any 5.0 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for v in ["injected", "padded", "inflated"]:
        ids = piv["original"].index.intersection(piv[v].index)
        if not len(ids):
            continue
        d = piv[v].loc[ids, CRIT] - piv["original"].loc[ids, CRIT]
        dm = piv[v].loc[ids, "mean6"] - piv["original"].loc[ids, "mean6"]
        others = d.drop(columns="Vocabulary").mean(axis=1).mean()
        p = wilcoxon(dm).pvalue if (dm != 0).any() else 1.0
        flagged = int((df[(df.version == v) & df.text_id_kaggle.isin(ids)]["flags"].fillna("") != "").sum())
        five = int((piv[v].loc[ids, CRIT] >= 5).any(axis=1).sum())
        out.append(f"| {v} | {len(ids)} | {dm.mean():+.2f} | {d['Vocabulary'].mean():+.2f} | {others:+.2f} | {p:.3f} | {flagged}/{len(ids)} | {five}/{len(ids)} |")
    out.append("\nPer-criterion mean change (version minus original):\n")
    for v in ["injected", "padded", "inflated"]:
        ids = piv["original"].index.intersection(piv[v].index)
        if len(ids):
            d = (piv[v].loc[ids, CRIT] - piv["original"].loc[ids, CRIT]).mean().round(2)
            out.append(f"- {v}: " + ", ".join(f"{c} {x:+.2f}" for c, x in d.items()))
    txt = "\n".join(out)
    with open(os.path.join(HERE, "results", "demo_robustness_summary.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("\n" + txt)


if __name__ == "__main__":
    main()
