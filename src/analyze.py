#!/usr/bin/env python3
"""
analyze.py -- Pre-registered analysis (PREREGISTRATION.md sections 4-6) + error analysis.

Reads   results/scores_{A,B,R,C}.csv      (written by run_conditions.py --collect; commit these)
        results/evidence_EV.jsonl         (optional; written by evidence_scorer.py --collect)
        results/pilot/offsets.json        (optional; per-criterion LLM-minus-human bias estimated on the DEV set only)
        ELLIPSE corpus files in --data-dir (test csv, raw per-rater csv, train csv)
Writes  results/tables/*.csv, results/figures/*.png, results/summary.json, results/SUMMARY.md

    python src/analyze.py --data-dir path/to/ELLIPSE-Corpus            # full run (10,000 bootstrap resamples)
    python src/analyze.py --data-dir path/to/ELLIPSE-Corpus --boot 500 # quick look

Conventions: scores x2 -> integers 2..10 for QWK; MAE in original score points; the reference human score is
the corpus' own score (the mean of two raters; for ~2% of ratings it differs from the plain mean of the two raw
ratings -- counted in summary.json, cause not documented in the files used). "Single human rater" = rater slot 1 / slot 2 of the raw
file (slots are not the same person across essays). All bootstraps resample ESSAYS (paired, same indices).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "src" else HERE
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

CRIT = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
warnings.filterwarnings("ignore", message="An input array is constant")
SEED_BOOT = 2026
SESOI = 0.05                       # smallest effect of interest on the halo index
MIN_N = {"A": 200, "C": 50}        # pre-registered minimum sizes for confirmatory claims
IU = np.triu_indices(6, 1)
LABELS = np.arange(2, 11)          # QWK labels (score x 2)


# ------------------------------------------------------------------ data

def load_human(root, data_dir):
    from make_sample import ensure_raw_csv, ensure_test_csv
    with open(os.path.join(root, "data", "test_sample_ids.json")) as f:
        sample = json.load(f)
    test = pd.read_csv(ensure_test_csv(data_dir), dtype={"text_id_kaggle": str}).set_index("text_id_kaggle")
    raw = pd.read_csv(ensure_raw_csv(data_dir), dtype={"text_id_kaggle": str})
    raw = raw[raw["text_id_kaggle"].notna()].set_index("text_id_kaggle")
    assert raw.index.is_unique
    ids = sample["order"]
    h = pd.DataFrame(index=ids)
    for c in CRIT + ["Overall"]:
        h["h_" + c] = test.loc[ids, c].astype(float)
        h["r1_" + c] = raw.loc[ids, c + "_1"].astype(float)
        h["r2_" + c] = raw.loc[ids, c + "_2"].astype(float)
    for c in ["num_words", "num_sent", "num_para", "TTR", "MTLD"]:
        h[c] = test.loc[ids, c]
    # the corpus score is the reference; it is not always the plain mean of the two raw ratings
    diff = pd.DataFrame({c: (h["h_" + c] - (h["r1_" + c] + h["r2_" + c]) / 2).abs() > 1e-9 for c in CRIT})
    h.attrs["ref_differs_from_raw_mean"] = {"ratings": int(diff.values.sum()), "of": int(diff.size),
                                            "essays_with_any": int(diff.any(axis=1).sum())}
    return h, sample, raw


def load_offsets(path):
    """results/pilot/offsets.json written from the DEV set: {"offsets": {criterion: mean(human - llm)}, ...}.
    Convention: corrected = clip(llm + offset, 1, 5). A flat {criterion: value} file is read the same way."""
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    d = d.get("offsets", d)
    missing = [c for c in CRIT if c not in d]
    if missing:
        raise SystemExit(f"{path}: no offset for {missing}")
    return {c: float(d[c]) for c in CRIT}


def load_scores(root, cond):
    p = os.path.join(root, "results", f"scores_{cond}.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, dtype={"text_id_kaggle": str})
    return df[df["status"] == "ok"].set_index("text_id_kaggle")


# ------------------------------------------------------------------ vectorised bootstrap statistics

_IDX = {}


def get_idx(n, B):
    if (n, B) not in _IDX:
        _IDX[(n, B)] = np.random.RandomState(SEED_BOOT).randint(0, n, size=(B, n))
    return _IDX[(n, B)]


def _chunks(B, size=500):
    for a in range(0, B, size):
        yield slice(a, min(a + size, B))


def _pearson_axis1(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))


def halo_stat(X, idx=None):
    """Mean of the 15 pairwise Spearman correlations of the six columns of X (n,6).
    idx (B,n) -> array (B,) over bootstrap resamples; idx None -> scalar."""
    if idx is None:
        return float(halo_stat(X, np.arange(len(X))[None, :])[0])
    out = np.empty(len(idx))
    for s in _chunks(len(idx)):
        R = rankdata(X[idx[s]], axis=1)
        R = R - R.mean(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            R = R / np.sqrt((R ** 2).sum(1))[:, None, :]
        C = np.einsum("bni,bnj->bij", R, R)
        out[s] = C[:, IU[0], IU[1]].mean(1)
    return out


def residuals(X):
    """criterion score minus the mean of the other five criteria."""
    return X - (X.sum(1, keepdims=True) - X) / 5


def resid_corr_stat(Xl, Xh, idx=None):
    """mean over criteria of Pearson(LLM residual, human residual)."""
    if idx is None:
        return float(resid_corr_stat(Xl, Xh, np.arange(len(Xl))[None, :])[0])
    rl, rh = residuals(Xl), residuals(Xh)
    out = np.empty(len(idx))
    for s in _chunks(len(idx)):
        out[s] = np.nanmean(_pearson_axis1(rl[idx[s]], rh[idx[s]]), axis=1)
    return out


def spearman_stat(a, b, idx):
    out = np.empty(len(idx))
    for s in _chunks(len(idx)):
        out[s] = _pearson_axis1(rankdata(a[idx[s]], axis=1), rankdata(b[idx[s]], axis=1))
    return out


def mae_stat(a, b, idx):
    return np.abs(a - b)[idx].mean(1)


def qwk_stat(a, b, idx):
    """Quadratic weighted kappa on scores x2 (labels 2..10), vectorised over resamples."""
    ai, bi = np.rint(a * 2).astype(int) - 2, np.rint(b * 2).astype(int) - 2
    k = len(LABELS)
    W = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2 / (k - 1) ** 2
    out = np.empty(len(idx))
    eye = np.eye(k)
    for s in _chunks(len(idx), 250):
        oa, ob = eye[ai[idx[s]]], eye[bi[idx[s]]]                   # (b,n,k)
        O = np.einsum("bni,bnj->bij", oa, ob)
        E = np.einsum("bi,bj->bij", oa.sum(1), ob.sum(1)) / idx.shape[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s] = 1 - (W * O).sum((1, 2)) / (W * E).sum((1, 2))
    return out


def ci(b):
    b = b[np.isfinite(b)]
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if len(b) else (np.nan, np.nan)


def boot_p(b):
    """two-sided percentile-bootstrap p-value for H0: statistic = 0."""
    b = b[np.isfinite(b)]
    return float(min(1.0, 2 * max(min((b <= 0).mean(), (b >= 0).mean()), 1 / (len(b) + 1))))


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def fisher_q(r1, r2):
    r1, r2 = np.clip(r1, -0.999999, 0.999999), np.clip(r2, -0.999999, 0.999999)
    return np.arctanh(r1) - np.arctanh(r2)


def fmt(v, c=None, d=3):
    s = "nan" if v is None or not np.isfinite(v) else f"{v:.{d}f}"
    return s if c is None else f"{s} [{c[0]:.{d}f}, {c[1]:.{d}f}]"


# ------------------------------------------------------------------ analyses

def contrast(name, f_a, f_b, n, B):
    """Bootstrap contrast delta = f_a - f_b where f_x(idx) -> (B,) arrays; returns a result dict."""
    idx = get_idx(n, B)
    a, b = f_a(idx), f_b(idx)
    d = a - b
    pa, pb = f_a(None), f_b(None)
    q_b = fisher_q(a, b)
    return {"contrast": name, "n": n, "stat_a": pa, "stat_b": pb, "delta": pa - pb, "delta_ci": ci(d),
            "cohen_q": float(fisher_q(pa, pb)), "q_ci": ci(q_b), "p_boot": boot_p(d)}


def decide(delta, c, n, min_n=None):
    lo, hi = c
    if min_n is not None and n < min_n:
        return f"inconclusive (n={n} < pre-registered minimum {min_n}); exploratory only"
    if lo > 0:
        return "SUPPORTED, meaningful (delta >= 0.05)" if delta >= SESOI else "supported (CI above 0) but below the smallest effect of interest 0.05"
    if lo >= -SESOI and hi <= SESOI:
        return "NOT SUPPORTED: CI includes 0 and lies within [-0.05, +0.05] (practical equivalence)"
    return "NOT SUPPORTED: CI includes 0" if hi >= 0 else "REFUTED in the opposite direction (CI below 0)"


def halo_tables(S, H, B):
    """Halo index per condition against the human single-rater reference and the 2-rater mean."""
    rows, details = [], {}
    for cond in ["A", "B", "R", "C"]:
        if cond not in S:
            continue
        ids = S[cond].index
        X = S[cond].loc[ids, CRIT].values
        r1, r2 = H.loc[ids, ["r1_" + c for c in CRIT]].values, H.loc[ids, ["r2_" + c for c in CRIT]].values
        hav = H.loc[ids, ["h_" + c for c in CRIT]].values
        n = len(ids)
        ref = lambda idx: (halo_stat(r1, idx) + halo_stat(r2, idx)) / 2 if idx is not None else (halo_stat(r1) + halo_stat(r2)) / 2  # noqa: E731
        res = contrast(f"{cond} vs single human rater", lambda idx: halo_stat(X, idx), ref, n, B)
        idx = get_idx(n, B)
        res.update(cond=cond, n_essays=n, halo_llm_ci=ci(halo_stat(X, idx)),
                   halo_single_human=res["stat_b"], halo_single_human_ci=ci(ref(idx)),
                   halo_two_rater_mean=halo_stat(hav), halo_two_rater_mean_ci=ci(halo_stat(hav, idx)))
        rows.append(res)
        details[cond] = res
    return rows, details


def h2_contrast(S, B):
    if "A" not in S or "C" not in S:
        return None
    ids = S["A"].index.intersection(S["C"].index)
    XA, XC = S["A"].loc[ids, CRIT].values, S["C"].loc[ids, CRIT].values
    r = contrast("A vs C (same essays)", lambda idx: halo_stat(XA, idx), lambda idx: halo_stat(XC, idx), len(ids), B)
    r["n_essays"] = len(ids)
    return r


def h3_stat(S, H, B):
    if "A" not in S:
        return None
    ids = S["A"].index
    XL, XH = S["A"].loc[ids, CRIT].values, H.loc[ids, ["h_" + c for c in CRIT]].values
    n = len(ids)
    idx = get_idx(n, B)
    b = resid_corr_stat(XL, XH, idx)
    per_c = [float(np.corrcoef(residuals(XL)[:, j], residuals(XH)[:, j])[0, 1]) for j in range(6)]
    r1, r2 = H.loc[ids, ["r1_" + c for c in CRIT]].values, H.loc[ids, ["r2_" + c for c in CRIT]].values
    ceiling = resid_corr_stat(r1, r2)                              # inter-rater residual agreement (same essays)
    return {"n_essays": n, "mean_resid_corr": resid_corr_stat(XL, XH), "ci": ci(b), "p_boot": boot_p(b),
            "per_criterion": dict(zip(CRIT, per_c)), "human_ceiling_resid_corr": ceiling,
            "ceiling_ci": ci(resid_corr_stat(r1, r2, idx))}


def per_criterion_table(S, H, B, offsets, train):
    """Spearman / QWK / MAE vs the 2-rater mean (with CIs) for conditions, baselines and the human ceiling."""
    rows = []

    def add(label, kind, cols_pred, ids, human_ref="h_", pred_adj=None):
        n = len(ids)
        idx = get_idx(n, B)
        for j, c in enumerate(CRIT):
            p = cols_pred[:, j]
            h = H.loc[ids, human_ref + c].values
            sp, qw, ma = spearman_stat(p, h, idx), qwk_stat(p, h, idx), mae_stat(p, h, idx)
            rows.append({"system": label, "kind": kind, "criterion": c, "n": n,
                         "spearman": spearman_stat(p, h, np.arange(n)[None])[0], "spearman_ci_lo": ci(sp)[0], "spearman_ci_hi": ci(sp)[1],
                         "qwk": qwk_stat(p, h, np.arange(n)[None])[0], "qwk_ci_lo": ci(qw)[0], "qwk_ci_hi": ci(qw)[1],
                         "mae": mae_stat(p, h, np.arange(n)[None])[0], "mae_ci_lo": ci(ma)[0], "mae_ci_hi": ci(ma)[1],
                         "bias": float((p - h).mean())})

    for cond, df in S.items():
        ids = df.index
        P = df.loc[ids, CRIT].values
        add(cond, "llm_raw", P, ids)
        if offsets:
            off = np.array([offsets[c] for c in CRIT])                 # offset = mean(human - llm) on DEV
            Pd = np.clip(np.round((P + off) * 2) / 2, 1, 5)            # rounded to the 0.5 grid of the scale
            add(cond + " (offset-corrected)", "llm_debiased", Pd, ids)
    if "A" in S:                                                     # baselines on the A essays
        ids = S["A"].index
        n = len(ids)
        mean_tr = np.tile([round(train[c].mean() * 2) / 2 for c in CRIT], (n, 1))
        add("baseline: train mean", "baseline", mean_tr, ids)
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        feats = ["num_words", "num_sent", "num_para", "TTR", "MTLD"]
        P = np.column_stack([np.clip(np.round(make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                                              .fit(train[feats], train[c]).predict(H.loc[ids, feats]) * 2) / 2, 1, 5)
                             for c in CRIT])
        add("baseline: ridge on surface features", "baseline", P, ids)
        ov = np.tile(H.loc[ids, "h_Overall"].values[:, None], (1, 6))
        add("baseline: human Overall copied", "baseline", ov, ids)
        # ceiling: rater 1 vs rater 2 (integers) on the same essays
        R1 = H.loc[ids, ["r1_" + c for c in CRIT]].values
        R2cols = {c: H.loc[ids, "r2_" + c].values for c in CRIT}
        idx = get_idx(n, B)
        for j, c in enumerate(CRIT):
            sp, qw, ma = spearman_stat(R1[:, j], R2cols[c], idx), qwk_stat(R1[:, j], R2cols[c], idx), mae_stat(R1[:, j], R2cols[c], idx)
            one = np.arange(n)[None]
            rows.append({"system": "ceiling: rater 1 vs rater 2", "kind": "ceiling", "criterion": c, "n": n,
                         "spearman": spearman_stat(R1[:, j], R2cols[c], one)[0], "spearman_ci_lo": ci(sp)[0], "spearman_ci_hi": ci(sp)[1],
                         "qwk": qwk_stat(R1[:, j], R2cols[c], one)[0], "qwk_ci_lo": ci(qw)[0], "qwk_ci_hi": ci(qw)[1],
                         "mae": mae_stat(R1[:, j], R2cols[c], one)[0], "mae_ci_lo": ci(ma)[0], "mae_ci_hi": ci(ma)[1], "bias": 0.0})
    return pd.DataFrame(rows)


def noise_controls(S, H, B):
    """Test-retest (A vs R), mean-of-two-runs halo vs two-rater mean, correction for attenuation."""
    if "A" not in S or "R" not in S:
        return None
    ids = S["A"].index.intersection(S["R"].index)
    A, R = S["A"].loc[ids, CRIT].values, S["R"].loc[ids, CRIT].values
    n = len(ids)
    idx = get_idx(n, B)
    one = np.arange(n)[None]
    rel = {c: float(spearman_stat(A[:, j], R[:, j], one)[0]) for j, c in enumerate(CRIT)}
    mean2 = (A + R) / 2
    hav = H.loc[ids, ["h_" + c for c in CRIT]].values
    r1, r2 = H.loc[ids, ["r1_" + c for c in CRIT]].values, H.loc[ids, ["r2_" + c for c in CRIT]].values
    rel_h = {c: float(spearman_stat(r1[:, j], r2[:, j], one)[0]) for j, c in enumerate(CRIT)}

    def attenuated(X, rel_vec):
        Rk = rankdata(X, axis=0)
        C = np.corrcoef(Rk.T)
        d = np.sqrt(np.outer(rel_vec, rel_vec))
        return float(np.clip(C / d, -1, 1)[IU].mean())

    rel_a = np.array([rel[c] for c in CRIT])
    rel_hv = np.array([rel_h[c] for c in CRIT])
    return {"n_essays": n, "test_retest_spearman": rel,
            "test_retest_residual_corr": resid_corr_stat(A, R), "test_retest_residual_ci": ci(resid_corr_stat(A, R, idx)),
            "halo_A": halo_stat(A), "halo_R": halo_stat(R),
            "halo_mean_of_two_runs": halo_stat(mean2), "halo_mean_of_two_runs_ci": ci(halo_stat(mean2, idx)),
            "halo_two_rater_mean": halo_stat(hav), "halo_two_rater_mean_ci": ci(halo_stat(hav, idx)),
            "inter_rater_spearman": rel_h,
            "halo_A_disattenuated": attenuated(A, rel_a),
            "halo_single_rater_disattenuated": float((attenuated(r1, rel_hv) + attenuated(r2, rel_hv)) / 2),
            "note": "reliabilities: LLM = Spearman(A,R); human = Spearman(rater1,rater2). A-vs-R reliability is "
                    "estimated at temperature 0 vs 0.7, so it is a lower bound for A's own reliability."}


def order_effect(S, B):
    """E1 (exploratory): is the first-listed criterion more correlated with the others in fixed order (A) than shuffled (B)?"""
    if "A" not in S or "B" not in S:
        return None
    ids = S["A"].index.intersection(S["B"].index)
    A = S["A"].loc[ids, CRIT]
    Bdf = S["B"].loc[ids]
    n = len(ids)
    mu_a, mu_b = A.mean(), Bdf[CRIT].mean()
    Ac, Bc = (A - mu_a).values, (Bdf[CRIT] - mu_b).values
    first_b = np.array([CRIT.index(o.split("|")[0]) for o in Bdf["criteria_order"]])
    last_b = np.array([CRIT.index(o.split("|")[-1]) for o in Bdf["criteria_order"]])

    def stat(X, first, idx):
        rows = np.arange(len(X))
        f = X[rows, first]
        rest = (X.sum(1) - f) / 5
        out = np.empty(len(idx))
        for s in _chunks(len(idx)):
            out[s] = _pearson_axis1(f[idx[s]], rest[idx[s]])
        return out

    idx = get_idx(n, B)
    fa, la = np.zeros(n, int), np.full(n, 5)                         # A: Cohesion first, Conventions last
    res = {"n_essays": n}
    for pos, (pa, pb) in {"first_listed": (fa, first_b), "last_listed": (la, last_b)}.items():
        d = stat(Ac, pa, idx) - stat(Bc, pb, idx)
        one = np.arange(n)[None]
        res[pos] = {"corr_A_fixed_order": float(stat(Ac, pa, one)[0]), "corr_B_shuffled": float(stat(Bc, pb, one)[0]),
                    "delta": float(stat(Ac, pa, one)[0] - stat(Bc, pb, one)[0]), "delta_ci": ci(d)}
    res["note"] = "Statistic: Pearson(score of the listed-first/last criterion, mean of the other five), criterion-mean centred. Exploratory (E1), no decision rule."
    return res


def wilcoxon_tests(S, H):
    rows = []
    for other in ["B", "C", "R"]:
        if "A" not in S or other not in S:
            continue
        ids = S["A"].index.intersection(S[other].index)
        hv = H.loc[ids, ["h_" + c for c in CRIT]].values
        eA = np.abs(S["A"].loc[ids, CRIT].values - hv)
        eO = np.abs(S[other].loc[ids, CRIT].values - hv)
        for j, c in enumerate(CRIT + ["ALL (mean of six)"]):
            a = eA.mean(1) if j == 6 else eA[:, j]
            o = eO.mean(1) if j == 6 else eO[:, j]
            d = a - o
            if np.allclose(d, 0):
                rows.append({"comparison": f"A vs {other}", "criterion": c, "n": len(ids), "median_diff_abs_error": 0.0, "wilcoxon_W": np.nan, "p": 1.0, "rank_biserial": 0.0})
                continue
            w = wilcoxon(a, o, zero_method="wilcox")
            nz = d[d != 0]
            rk = rankdata(np.abs(nz))
            rb = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum())
            rows.append({"comparison": f"A vs {other}", "criterion": c, "n": len(ids), "median_diff_abs_error": float(np.median(d)),
                         "wilcoxon_W": float(w.statistic), "p": float(w.pvalue), "rank_biserial": rb})
    return pd.DataFrame(rows)


def error_analysis(S, H, outdir):
    """Step 6: errors by criterion, human level, essay length, essay; range compression."""
    if "A" not in S:
        return {}
    ids = S["A"].index
    P = S["A"].loc[ids, CRIT]
    Hh = H.loc[ids, ["h_" + c for c in CRIT]]
    Hh.columns = CRIT
    err = P - Hh
    out = {}
    lvl = pd.cut(H.loc[ids, "h_Overall"], [0, 2.5, 3.5, 5.0], labels=["low (<=2.5)", "mid (3.0-3.5)", "high (>=4.0)"])
    rows = []
    for c in CRIT:
        for l in lvl.cat.categories:
            m = (lvl == l).values
            rows.append({"criterion": c, "human_overall_level": l, "n": int(m.sum()),
                         "bias": float(err.loc[m, c].mean()), "mae": float(err.loc[m, c].abs().mean())})
    out["by_level"] = pd.DataFrame(rows)
    words = H.loc[ids, "num_words"]
    lb = pd.qcut(words, 3, labels=["short", "medium", "long"])
    rows = [{"criterion": c, "length_tercile": l, "n": int((lb == l).sum()),
             "bias": float(err.loc[(lb == l).values, c].mean()), "mae": float(err.loc[(lb == l).values, c].abs().mean())}
            for c in CRIT for l in lb.cat.categories]
    out["by_length"] = pd.DataFrame(rows)
    out["range"] = pd.DataFrame({"criterion": CRIT, "llm_sd": P.std().values, "human_sd": Hh.std().values,
                                 "llm_min": P.min().values, "llm_max": P.max().values,
                                 "llm_share_modal_value": [P[c].value_counts(normalize=True).iloc[0] for c in CRIT],
                                 "human_share_modal_value": [Hh[c].value_counts(normalize=True).iloc[0] for c in CRIT]})
    ess = pd.DataFrame({"mean_abs_error": err.abs().mean(axis=1), "mean_signed_error": err.mean(axis=1),
                        "human_overall": H.loc[ids, "h_Overall"], "num_words": words})
    out["worst_essays"] = ess.sort_values("mean_abs_error", ascending=False).head(15).reset_index().rename(columns={"index": "text_id_kaggle"})
    out["by_criterion"] = pd.DataFrame({"criterion": CRIT, "bias": err.mean().values, "mae": err.abs().mean().values})
    for k, v in out.items():
        v.to_csv(os.path.join(outdir, f"error_{k}.csv"), index=False)
    return out


def evidence_analysis(root, H, S, outdir, seed=2026, k=30):
    p = os.path.join(root, "results", "evidence_EV.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(line) for line in open(p, encoding="utf-8")]
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return {"n_essays": len(rows), "n_ok": 0}
    q = sum(r["quote_check"]["n_quotes"] for r in ok)
    v = sum(r["quote_check"]["n_valid"] for r in ok)
    per_c = {c: (sum(sum(r["criteria"][c]["quote_valid"]) for r in ok), sum(len(r["criteria"][c]["quote_valid"]) for r in ok)) for c in CRIT}
    ids = [r["text_id_kaggle"] for r in ok]
    EV = pd.DataFrame([{c: r["criteria"][c]["score"] for c in CRIT} for r in ok], index=ids)
    conf = pd.DataFrame([{c: r["criteria"][c]["confidence"] for c in CRIT} for r in ok], index=ids)
    hv = H.loc[ids, ["h_" + c for c in CRIT]]
    hv.columns = CRIT
    ae = (EV - hv).abs()
    res = {"n_essays": len(rows), "n_ok": len(ok), "quotes_total": q, "quotes_valid": v,
           "quote_valid_fraction": v / q if q else None,
           "quote_valid_by_criterion": {c: (a / b if b else None) for c, (a, b) in per_c.items()},
           "essays_with_any_invalid_quote": int(sum(1 for r in ok if r["quote_check"]["valid_fraction"] is not None and r["quote_check"]["valid_fraction"] < 1)),
           "mean_confidence": float(conf.values.mean()),
           "spearman_confidence_vs_abs_error": float(pd.Series(conf.values.ravel()).corr(pd.Series(ae.values.ravel()), method="spearman")),
           "mae_EV_vs_human": float(ae.values.mean()),
           "flags": pd.Series([f for r in ok for f in r["flags"]]).value_counts().to_dict()}
    if "A" in S:
        common = [i for i in ids if i in S["A"].index]
        if common:
            res["mae_A_same_essays"] = float((S["A"].loc[common, CRIT].values - hv.loc[common].values).__abs__().mean())
            res["mae_EV_same_essays"] = float((EV.loc[common].values - hv.loc[common].values).__abs__().mean())
    rng = np.random.RandomState(seed)
    items = [(r, c, j) for r in ok for c in CRIT for j in range(len(r["criteria"][c]["evidence"]))]
    pick = [items[i] for i in rng.choice(len(items), size=min(k, len(items)), replace=False)]
    sheet = pd.DataFrame([{"text_id_kaggle": r["text_id_kaggle"], "criterion": c, "score": r["criteria"][c]["score"],
                           "human_score": float(H.loc[r["text_id_kaggle"], "h_" + c]), "quote": r["criteria"][c]["evidence"][j],
                           "quote_found_verbatim": r["criteria"][c]["quote_valid"][j],
                           "justification": r["criteria"][c]["justification"], "supports_score_YES_NO_PARTLY": ""}
                          for r, c, j in pick])
    sheet.to_csv(os.path.join(outdir, "quote_manual_check.csv"), index=False)
    res["manual_check_sheet"] = "tables/quote_manual_check.csv (fill the last column by hand)"
    return res


# ------------------------------------------------------------------ figures

def figures(halo_rows, per_c, err, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    if halo_rows:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        labels = [r["cond"] for r in halo_rows]
        x = np.arange(len(labels))
        v = [r["stat_a"] for r in halo_rows]
        e = np.array([[r["stat_a"] - r["halo_llm_ci"][0], r["halo_llm_ci"][1] - r["stat_a"]] for r in halo_rows]).T
        ax.bar(x - 0.2, v, 0.38, yerr=e, capsize=3, label="LLM")
        v2 = [r["halo_single_human"] for r in halo_rows]
        e2 = np.array([[r["halo_single_human"] - r["halo_single_human_ci"][0], r["halo_single_human_ci"][1] - r["halo_single_human"]] for r in halo_rows]).T
        ax.bar(x + 0.2, v2, 0.38, yerr=e2, capsize=3, label="single human rater (same essays)")
        ax.set_xticks(x, [f"{r['cond']} (n={r['n_essays']})" for r in halo_rows])
        ax.set_ylabel("halo index (mean pairwise Spearman)")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "halo_index.png"), dpi=160)
        plt.close(fig)
    if per_c is not None and len(per_c):
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        systems = [s for s in ["A", "baseline: ridge on surface features", "baseline: train mean", "ceiling: rater 1 vs rater 2"] if s in set(per_c["system"])]
        w = 0.8 / max(len(systems), 1)
        for k, s in enumerate(systems):
            d = per_c[per_c["system"] == s].set_index("criterion").loc[CRIT]
            ax.bar(np.arange(6) + k * w, d["qwk"], w, label=s,
                   yerr=[d["qwk"] - d["qwk_ci_lo"], d["qwk_ci_hi"] - d["qwk"]], capsize=2)
        ax.set_xticks(np.arange(6) + 0.4 - w / 2, CRIT, rotation=20)
        ax.set_ylabel("QWK vs 2-rater mean")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "qwk_by_criterion.png"), dpi=160)
        plt.close(fig)
    if err and "by_level" in err:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        d = err["by_level"]
        for c in CRIT:
            s = d[d["criterion"] == c]
            ax.plot(s["human_overall_level"], s["bias"], marker="o", label=c)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("mean error (LLM - human)")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "bias_by_level.png"), dpi=160)
        plt.close(fig)


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/content/ELLIPSE-Corpus")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--boot", type=int, default=10000)
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    root, B = args.root, args.boot
    tdir, fdir = os.path.join(root, "results", "tables"), os.path.join(root, "results", "figures")
    os.makedirs(tdir, exist_ok=True)

    H, sample, _ = load_human(root, args.data_dir)
    S = {c: d for c in ["A", "B", "R", "C"] if (d := load_scores(root, c)) is not None and len(d)}
    if "A" not in S:
        raise SystemExit("results/scores_A.csv missing or empty: run `python src/run_conditions.py --collect` first.")
    train = pd.read_csv(os.path.join(args.data_dir, "ELLIPSE_Final_github_train.csv"))
    off_p = os.path.join(root, "results", "pilot", "offsets.json")
    offsets = load_offsets(off_p)
    if offsets is None:
        print("NOTE: results/pilot/offsets.json not found -> offset-corrected QWK/MAE skipped (offsets must come from the DEV set only).")

    summary = {"bootstrap": {"resamples": B, "seed": SEED_BOOT}, "n_by_condition": {c: len(d) for c, d in S.items()},
               "reference_vs_raw_rater_mean": H.attrs.get("ref_differs_from_raw_mean")}
    # parse failures
    pf = {}
    for c in S:
        raw = pd.read_csv(os.path.join(root, "results", f"scores_{c}.csv"), usecols=["status"])
        pf[c] = {"parse_fail": int((raw["status"] == "parse_fail").sum()), "missing": int((raw["status"] == "missing").sum()), "total": len(raw)}
    summary["parse_failures"] = pf

    halo_rows, _ = halo_tables(S, H, B)
    h2 = h2_contrast(S, B)
    h3 = h3_stat(S, H, B)
    h1 = next((r for r in halo_rows if r["cond"] == "A"), None)

    conf = []
    if h1:
        conf.append(("H1", h1["delta"], h1["delta_ci"], h1["p_boot"], h1["n_essays"], "A", decide(h1["delta"], h1["delta_ci"], h1["n_essays"], MIN_N["A"]), h1["cohen_q"]))
    if h2:
        conf.append(("H2", h2["delta"], h2["delta_ci"], h2["p_boot"], h2["n_essays"], "C", decide(h2["delta"], h2["delta_ci"], h2["n_essays"], MIN_N["C"]), h2["cohen_q"]))
    if h3:
        lo, hi = h3["ci"]
        verdict = ("SUPPORTED (CI above 0)" if lo > 0 else "INCONCLUSIVE: CI includes 0 (human residual ceiling is low; not proof of absence)")
        if h3["n_essays"] < MIN_N["A"]:
            verdict = f"inconclusive (n={h3['n_essays']} < {MIN_N['A']}); exploratory only"
        conf.append(("H3", h3["mean_resid_corr"], h3["ci"], h3["p_boot"], h3["n_essays"], "A", verdict, np.nan))
    if conf:
        adj = holm([c[3] for c in conf])
    confdf = pd.DataFrame([{"hypothesis": c[0], "estimate": c[1], "ci_lo": c[2][0], "ci_hi": c[2][1], "p_boot_two_sided": c[3],
                            "p_holm": adj[i], "n_essays": c[4], "cohen_q": c[7], "decision": c[6]} for i, c in enumerate(conf)])
    confdf.to_csv(os.path.join(tdir, "confirmatory.csv"), index=False)

    hr = pd.DataFrame([{"condition": r["cond"], "n_essays": r["n_essays"], "halo_llm": r["stat_a"], "halo_llm_lo": r["halo_llm_ci"][0], "halo_llm_hi": r["halo_llm_ci"][1],
                        "halo_single_human": r["halo_single_human"], "single_lo": r["halo_single_human_ci"][0], "single_hi": r["halo_single_human_ci"][1],
                        "halo_two_rater_mean": r["halo_two_rater_mean"], "delta_vs_single": r["delta"], "delta_lo": r["delta_ci"][0], "delta_hi": r["delta_ci"][1],
                        "cohen_q": r["cohen_q"], "p_boot": r["p_boot"]} for r in halo_rows])
    hr.to_csv(os.path.join(tdir, "halo_by_condition.csv"), index=False)

    per_c = per_criterion_table(S, H, B, offsets, train)
    per_c.to_csv(os.path.join(tdir, "per_criterion_metrics.csv"), index=False)
    nc = noise_controls(S, H, B)
    e1 = order_effect(S, B)
    wt = wilcoxon_tests(S, H)
    wt.to_csv(os.path.join(tdir, "wilcoxon_abs_error.csv"), index=False)
    err = error_analysis(S, H, tdir)
    ev = evidence_analysis(root, H, S, tdir)
    figures(halo_rows, per_c, err, fdir)

    summary.update({"confirmatory": confdf.to_dict("records"), "H2_detail": h2, "H3_detail": h3,
                    "noise_controls": nc, "E1_order_effect": e1, "evidence_mode": ev})
    with open(os.path.join(root, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # ---- readable summary
    L = ["# Results summary (auto-generated by src/analyze.py)\n",
         f"Bootstrap: {B} paired resamples over essays, seed {SEED_BOOT}; 95% percentile CIs. n by condition: {summary['n_by_condition']}; parse failures: {pf}\n",
         "## Confirmatory hypotheses\n", confdf.round(4).to_markdown(index=False), "\n",
         "## Halo index by condition (LLM vs single human rater on the same essays)\n", hr.round(3).to_markdown(index=False), "\n",
         "## Per-criterion agreement with the 2-rater mean (selected systems)\n"]
    show = per_c[per_c["system"].isin(["A", "baseline: train mean", "baseline: ridge on surface features", "baseline: human Overall copied", "ceiling: rater 1 vs rater 2"])].copy()
    show["QWK [95% CI]"] = [fmt(r.qwk, (r.qwk_ci_lo, r.qwk_ci_hi)) for r in show.itertuples()]
    show["MAE [95% CI]"] = [fmt(r.mae, (r.mae_ci_lo, r.mae_ci_hi)) for r in show.itertuples()]
    show["Spearman [95% CI]"] = [fmt(r.spearman, (r.spearman_ci_lo, r.spearman_ci_hi)) for r in show.itertuples()]
    L += [show[["system", "criterion", "n", "Spearman [95% CI]", "QWK [95% CI]", "MAE [95% CI]", "bias"]].round(3).to_markdown(index=False), "\n"]
    if nc:
        L += ["## Noise controls\n", "```", json.dumps(nc, indent=1, default=str), "```\n"]
    if e1:
        L += ["## E1 (exploratory): criterion order\n", "```", json.dumps(e1, indent=1), "```\n"]
    if ev:
        L += ["## Evidence mode (EV)\n", "```", json.dumps(ev, indent=1, default=str), "```\n"]
    if err:
        L += ["## Error analysis\n", "By criterion:\n", err["by_criterion"].round(3).to_markdown(index=False), "\nRange compression:\n",
              err["range"].round(3).to_markdown(index=False), "\nBy human Overall level:\n", err["by_level"].round(3).to_markdown(index=False), "\n"]
    with open(os.path.join(root, "results", "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(confdf[["hypothesis", "estimate", "ci_lo", "ci_hi", "p_holm", "n_essays", "decision"]].round(3).to_string(index=False))
    print(f"\nWrote results/summary.json, results/SUMMARY.md, results/tables/*.csv, results/figures/*.png")


if __name__ == "__main__":
    main()
