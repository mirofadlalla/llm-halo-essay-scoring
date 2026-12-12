#!/usr/bin/env python3
"""
make_report.py -- Builds the technical report PDF (max 6 pages) from results/ tables.

    python report/make_report.py                       # uses ./results, writes report/technical_report.pdf
    python report/make_report.py --root path --out x.pdf

Numbers in tables/figures are read from results/tables/*.csv, results/summary.json and results/pilot/offsets.json.
Numbers quoted inside sentences were checked against those files when the report was written; the manipulation-check
numbers (section 3.6) come from results/demo_robustness_summary.md and are entered in MANIP below.
EDIT the two author fields (MANUAL_CHECK and the date) before submission.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

CRIT = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]

# ---- EDIT BEFORE SUBMISSION ------------------------------------------------------------------------------
MANUAL_CHECK = ("<b>Do the quotes support the score?</b> 30 randomly drawn (quote, score) pairs were rated YES / PARTLY / NO "
                "(does the quote show the weakness or strength the justification cites, at about the severity of the score?). "
                "<b>The first-pass ratings were made by the AI assistant (Claude); I then reviewed all 30 and changed 7.</b> "
                "Final ratings and reasons: results/tables/quote_manual_check.csv.")
# manipulation check, first 10 essays of the frozen sample (results/demo_robustness_summary.md)
MANIP = {"injected": (-0.05, 0.547, "10/10", "0/10"), "padded": (-0.29, 0.002, "10/10", "0/10"),
         "inflated": (-0.07, 0.078, "1/10", "0/10")}
MANIP_BASE = (1.89, 3.23)   # mean of six criteria: LLM original, human
# -----------------------------------------------------------------------------------------------------------

FONT_DIR = "/usr/share/fonts/truetype/dejavu/"


def register_fonts():
    names = {"R": "DejaVuSansCondensed.ttf", "B": "DejaVuSansCondensed-Bold.ttf",
             "I": "DejaVuSansCondensed-Oblique.ttf", "BI": "DejaVuSansCondensed-BoldOblique.ttf"}
    for k, f in names.items():
        pdfmetrics.registerFont(TTFont("DV" + k, os.path.join(FONT_DIR, f)))
    pdfmetrics.registerFontFamily("DVR", normal="DVR", bold="DVB", italic="DVI", boldItalic="DVBI")


def figure(tabs, root, path):
    halo = pd.read_csv(os.path.join(tabs, "halo_by_condition.csv"))
    pc = pd.read_csv(os.path.join(tabs, "per_criterion_metrics.csv"))
    lvl = pd.read_csv(os.path.join(tabs, "error_by_level.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw={"width_ratios": [1, 1.5, 1]})
    a = ax[0]
    x = np.arange(len(halo))
    a.bar(x - 0.2, halo.halo_llm, 0.38, label="LLM",
          yerr=[halo.halo_llm - halo.halo_llm_lo, halo.halo_llm_hi - halo.halo_llm], capsize=2, color="#2b6cb0")
    a.bar(x + 0.2, halo.halo_single_human, 0.38, label="single human rater",
          yerr=[halo.halo_single_human - halo.single_lo, halo.single_hi - halo.halo_single_human], capsize=2, color="#a0aec0")
    a.set_xticks(x, [f"{c}\nn={n}" for c, n in zip(halo.condition, halo.n_essays)], fontsize=7)
    a.set_ylim(0, 1.18)
    a.set_ylabel("halo index (mean pairwise Spearman)", fontsize=7)
    a.legend(fontsize=6.5, loc="upper left", ncol=2)
    a.set_title("(a) Halo index, 95% CI", fontsize=8)
    b = ax[1]
    systems = [("A", "A raw", "#c05621"), ("A (offset-corrected)", "A offset-corrected", "#2b6cb0"),
               ("baseline: ridge on surface features", "ridge (surface features)", "#718096"),
               ("ceiling: rater 1 vs rater 2", "human rater vs rater", "#2f855a")]
    w = 0.2
    for k, (s, lab, col) in enumerate(systems):
        d = pc[pc.system == s].set_index("criterion").loc[CRIT]
        b.bar(np.arange(6) + (k - 1.5) * w, d.qwk, w, label=lab, color=col,
              yerr=[d.qwk - d.qwk_ci_lo, d.qwk_ci_hi - d.qwk], capsize=1.5, error_kw={"lw": 0.7})
    b.set_xticks(np.arange(6), [c[:6] + "." if len(c) > 9 else c for c in CRIT], fontsize=7)
    b.set_ylabel("QWK vs 2-rater mean", fontsize=7)
    b.legend(fontsize=6, ncol=2, loc="upper left")
    b.set_ylim(0, 1.05)
    b.set_title("(b) Agreement per criterion (n=300)", fontsize=8)
    c = ax[2]
    order = ["low (<=2.5)", "mid (3.0-3.5)", "high (>=4.0)"]
    for cr in CRIT:
        d = lvl[lvl.criterion == cr].set_index("human_overall_level").loc[order]
        c.plot(["low", "mid", "high"], d.bias, marker="o", ms=3, lw=1, label=cr)
    c.axhline(0, color="k", lw=0.5)
    c.set_ylabel("raw bias (LLM - human)", fontsize=7)
    c.set_xlabel("human Overall level", fontsize=7)
    c.legend(fontsize=6, ncol=2)
    c.set_title("(c) Bias grows with essay quality", fontsize=8)
    for a_ in ax:
        a_.tick_params(labelsize=7)
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def build(root, out):
    register_fonts()
    tabs = os.path.join(root, "results", "tables")
    S = json.load(open(os.path.join(root, "results", "summary.json")))
    conf = pd.read_csv(os.path.join(tabs, "confirmatory.csv")).set_index("hypothesis")
    halo = pd.read_csv(os.path.join(tabs, "halo_by_condition.csv")).set_index("condition")
    pc = pd.read_csv(os.path.join(tabs, "per_criterion_metrics.csv"))
    rng = pd.read_csv(os.path.join(tabs, "error_range.csv")).set_index("criterion")
    off = json.load(open(os.path.join(root, "results", "pilot", "offsets.json")))
    off = off.get("offsets", off)
    h3, nc, e1, ev, h2 = S["H3_detail"], S["noise_controls"], S["E1_order_effect"], S["evidence_mode"], S["H2_detail"]
    figpath = os.path.join(os.path.dirname(out) or ".", "fig_results.png")
    figure(tabs, root, figpath)

    base = ParagraphStyle("b", fontName="DVR", fontSize=9.6, leading=12.2, alignment=TA_JUSTIFY, spaceAfter=3.2)
    h1s = ParagraphStyle("h1", parent=base, fontName="DVB", fontSize=11, leading=13, spaceBefore=6, spaceAfter=2.5,
                         textColor=colors.HexColor("#1a365d"), alignment=0, keepWithNext=1)
    h2s = ParagraphStyle("h2", parent=base, fontName="DVB", fontSize=9.8, leading=11.8, spaceBefore=3, spaceAfter=1.5, alignment=0, keepWithNext=1)
    ttl = ParagraphStyle("t", parent=base, fontName="DVB", fontSize=13.5, leading=16, alignment=0, spaceAfter=2)
    sub = ParagraphStyle("s", parent=base, fontSize=8.2, textColor=colors.HexColor("#4a5568"), alignment=0, spaceAfter=3)
    cap = ParagraphStyle("c", parent=base, fontSize=8.2, leading=10, textColor=colors.HexColor("#2d3748"), spaceAfter=4)
    cell = ParagraphStyle("cell", parent=base, fontSize=8.0, leading=9.6, alignment=0, spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="DVB")
    ref = ParagraphStyle("ref", parent=base, fontSize=8.2, leading=9.8, leftIndent=9, firstLineIndent=-9, spaceAfter=1.2, alignment=0)
    P = lambda t, s=base: Paragraph(t, s)  # noqa: E731
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    f2 = lambda v: f"{v:.2f}"  # noqa: E731
    ci = lambda v, lo, hi, f=f3: f"{f(v)} [{f(lo)}, {f(hi)}]"  # noqa: E731

    def A(s):
        return pc[pc.system == s].set_index("criterion").loc[CRIT]

    a_raw, a_cor = A("A"), A("A (offset-corrected)")
    ridge, ceil = A("baseline: ridge on surface features"), A("ceiling: rater 1 vs rater 2")
    ovr = pc[pc.system == "baseline: human Overall copied"].qwk.mean()
    story = []
    story += [P("Do LLM criterion scores carry criterion-specific information, or one general impression?", ttl),
              P("A pre-registered halo analysis of LLM essay scoring on the ELLIPSE corpus · Omar Fadlallah · December 2026 · "
                "research question 2 (can LLMs tell the criteria apart?) of the challenge brief", sub)]
    story += [P(
        f"<b>Abstract.</b> I scored 300 held-out ELLIPSE essays on six criteria with an open-weight 27B model (qwen/qwen3.8-27b, Groq free tier) "
        f"and measured how alike the six scores are (halo index = mean pairwise Spearman correlation). The model's six scores were more alike than those of a single human rater "
        f"({halo.loc['A','halo_llm']:.3f} vs {halo.loc['A','halo_single_human']:.3f}; difference {conf.loc['H1','estimate']:+.3f}, 95% CI [{conf.loc['H1','ci_lo']:.3f}, {conf.loc['H1','ci_hi']:.3f}], H1 supported), "
        f"but that gap is largely explained by the model being less noisy (after correction for unreliability, {nc['halo_A_disattenuated']:.2f} vs {nc['halo_single_rater_disattenuated']:.2f}). "
        f"Scoring the six criteria in six separate calls did <i>not</i> reduce the halo; it raised it (H2 reversed, {conf.loc['H2','estimate']:+.3f} [{conf.loc['H2','ci_lo']:.3f}, {conf.loc['H2','ci_hi']:.3f}]). "
        f"After removing the shared component, the model's criterion-specific residuals correlate with the humans' ({conf.loc['H3','estimate']:.3f}) about as much as two human raters' residuals correlate with each other ({h3['human_ceiling_resid_corr']:.3f}); the signal is concentrated in Conventions and Cohesion. "
        f"Raw scores are about 1.3 points too low; with a bias offset estimated on a separate 40-essay development set, agreement with humans (mean QWK {a_cor.qwk.mean():.2f}) reaches the level of human-human agreement ({ceil.qwk.mean():.2f}, a conservative ceiling).")]

    # ---------------- 1. context
    story += [P("1. Context, gap and question", h1s)]
    story += [P(
        "<b>Data and rubric.</b> ELLIPSE (Crossley et al., 2023) holds about 6,500 argumentative essays by US grade 8–12 English language learners, each scored by two trained raters "
        "on cohesion, syntax, vocabulary, phraseology, grammar and conventions (plus an overall score), 1.0–5.0 in half-point steps; the corpus score is the average of the two raters. "
        "<b>Halo.</b> Ratings of different traits correlate more than they should when one rater gives all of them (Thorndike, 1920). Lai, Wolfe and Vickers (2015) separate <i>true</i> halo (quality really is general) from <i>illusory</i> halo "
        "(a global impression leaking into each score) and show that single raters inflate inter-trait correlations. "
        "<b>LLM scoring.</b> Bannò, Knill and Gales (2026) report that an LLM prompted for a <i>holistic</i> score correlates with analytic scores about as well as when prompted for the aspect itself, and argue that rank correlations then hide halo; "
        "Bannò et al. (2024) first tested GPT-4 for L2 analytic scoring. On ELLIPSE, Kucia et al. (2026) find that LLMs score the language traits (grammar, conventions) more harshly than humans, that short keyword prompts do at least as well as long rubric prompts, "
        "and that such offsets can be estimated from small human-labelled sets. "
        "<b>Gap.</b> As far as my (limited) search showed, nobody has compared the inter-criterion structure of LLM scores with that of a <i>single human rater</i> on ELLIPSE, nor joint versus separate calls, "
        "nor asked whether any criterion-specific information survives once the general impression is removed. "
        "This matters because criterion scores are sold as diagnostic feedback: if they are one impression repeated six times, they cannot diagnose.")]
    story += [P(
        "<b>Question and pre-registered hypotheses</b> (directions fixed before analysis). <b>H1:</b> the halo index of the joint-call LLM scores exceeds that of a single human rater. "
        "<b>H2:</b> six <i>separate</i> calls give a lower halo index than one joint call. <b>H3:</b> criterion-specific residuals (score minus mean of the other five) correlate positively with the human residuals, but weakly, bounded by the human inter-rater ceiling. "
        "<b>E1</b> (exploratory): the first-listed criterion correlates more with the rest when the criterion order is fixed than when it is shuffled. "
        "Refutation rules: H1 and H2 are refuted if the 95% CI of the difference includes 0 or lies below it; H3 if the CI of the residual correlation includes 0 (then reported as inconclusive); "
        "smallest effect of interest 0.05.")]

    # ---------------- 2. method
    story += [P("2. Design and methods", h1s)]
    story += [P(
        "<b>Data split and sample.</b> I used the official split (train 3,911 / test 2,571 essays). The whole test split (39.7% of the corpus) was held out; because of free-tier quota I evaluated a "
        "<b>frozen stratified sample of 300 test essays</b> (11.7% of the test split, 4.6% of the corpus; strata by human Overall: low ≤2.5 n=79, mid 3.0–3.5 n=171, high ≥4.0 n=50; seed 42; file SHA-256 in the repository). "
        "A <b>development set of 40 train essays</b> was used only for model selection and for the bias offsets. Baselines were trained on the train split. The model never saw human scores, only the essay text.")]
    cond = [[P("Cond.", cellb), P("What varies (everything else fixed)", cellb), P("n essays", cellb), P("Temp.", cellb)],
            [P("A", cell), P("one call, all six criteria, fixed order (primary)", cell), P("300", cell), P("0", cell)],
            [P("B", cell), P("as A, criteria in a seeded random order per essay", cell), P("100", cell), P("0", cell)],
            [P("C", cell), P("six separate calls, one criterion each", cell), P("80", cell), P("0", cell)],
            [P("R", cell), P("repeat of A (test-retest / noise control)", cell), P("100", cell), P("0.7", cell)],
            [P("EV", cell), P("evidence mode: full ELLIPSE rubric, 1–3 verbatim quotes, justification, score, confidence", cell), P("50", cell), P("0", cell)]]
    t = Table(cond, colWidths=[1.3 * cm, 11.6 * cm, 2.2 * cm, 1.6 * cm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                           ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    story += [t, Spacer(1, 3)]
    story += [P(
        "<b>Model and prompts.</b> <i>qwen/qwen3.8-27b</i> through the Groq API: open weights, free tier, and the highest-scoring of the three open-weight models I compared on a 40-essay development set, by a selection rule fixed in advance "
        "(mean Spearman 0.56, versus 0.39 for gpt-oss-120b and 0.23 for gpt-oss-20b; with n=40 these differences are indicative and were not tested). "
        "The Qwen figure and the bias offsets come from a repeat of the dev run (0.563 in the first run) because the first per-essay file was not saved; the two other figures come from the first run's console output. "
        "A and B use a concise keyword prompt (criterion names, 1.0–5.0 scale, JSON output, essay wrapped in tags with an instruction to ignore instructions inside it), chosen for token budget and because keyword prompts did at least as well as long rubric prompts on ELLIPSE (Kucia et al., 2026). "
        "Only the question structure differs between conditions. Up to two retries on parse failure; there were none (0 of 580 essay-level records failed to parse). "
        "<b>Rubric encoding.</b> The official ELLIPSE rubric document is converted by <i>make_rubric.py</i> into <i>rubric.json</i> (six criteria × five level descriptors plus key terms) and given in full to the evidence scorer (EV, also the live demo). "
        "EV answers in the order evidence → justification → score → confidence, and every quote is searched in the essay (whitespace and quote-mark normalised, case-sensitive, fragments around “…” checked separately).")]
    story += [P(
        "<b>Metrics.</b> Halo index = mean of the 15 pairwise Spearman correlations of the six criterion scores. Human reference for H1 is a <i>single</i> rater (rater slot 1 and 2 of the raw file, averaged), the fair comparison for one model run; the two-rater mean is a secondary reference. "
        "Agreement with the corpus score: Spearman, quadratic weighted kappa (QWK, scores×2 as integers) and mean absolute error (MAE), per criterion. Because the model is biased low, QWK and MAE are reported raw and after adding a per-criterion offset "
        f"(mean human − LLM on the dev set; {min(off.values()):.2f} to {max(off.values()):.2f}, mean {np.mean(list(off.values())):.2f}), clipped to 1–5 and rounded to 0.5. "
        "Baselines: train mean; ridge regression on surface features (words, sentences, paragraphs, TTR, MTLD); and the human Overall score copied to all six criteria (an oracle for “general quality only”, since it comes from the same raters). "
        "Ceiling: rater 1 vs rater 2 on the same essays (conservative, because it compares a single rater to a single rater whereas the model is compared with a two-rater mean). "
        "<b>Statistics.</b> Paired bootstrap over essays (10,000 resamples, seed 2026, identical indices across conditions), percentile 95% CIs; effect sizes are the raw difference and Cohen's q (difference of Fisher-z values); Holm correction over the three confirmatory contrasts; "
        "Wilcoxon signed-rank tests on per-essay absolute errors (secondary). The H3 statistic is the mean over criteria of the Pearson correlation between LLM and human residuals. "
        "<b>Noise control:</b> test-retest reliability (A vs R), the mean of two LLM runs versus the two-rater mean, and a correction for attenuation (Spearman, 1904).")]
    story += [P(
        "<b>Threats to validity (named before the run).</b> Possible training-data contamination (ELLIPSE is public); noise versus halo (a noisier scorer shows lower correlations); one model, one prompt, one provider; hosted models can change silently; "
        "small samples for B, C, R; prompt sensitivity (not varied). <b>Timeline and provenance.</b> According to the Status section of the protocol, it was drafted on 8 December 2026, before the first API call. Condition A ran on 8 December (22:57–23:30); B started at 23:02 while A was still running; "
        "R and C followed on 9 December (C finished 13:18). The first Git commit and the tag <i>prereg-v1</i> are dated 9 December (see the Git history); according to the Status section of the protocol they were made after A had been run and B had started, but before any model output was inspected or analysed. "
        "The tag therefore does not prove that the protocol preceded <i>all</i> data collection. "
        "The analysis script, the evidence scorer, the demo and the manipulation check were implemented and run after that commit. "
        "Deviations are listed in Section 6.")]

    # ---------------- 3. results
    story += [P("3. Results", h1s)]
    story += [P("3.1 Confirmatory hypotheses", h2s)]
    rows = [[P(x, cellb) for x in ["Hyp.", "Contrast", "Estimate [95% CI]", "Holm p", "n", "Outcome"]]]
    def r(h, name, outcome):
        return [P(h, cell), P(name, cell), P(ci(conf.loc[h, "estimate"], conf.loc[h, "ci_lo"], conf.loc[h, "ci_hi"]), cell),
                P("0.001" if conf.loc[h, "p_holm"] < 0.0015 else f"{conf.loc[h,'p_holm']:.3f}", cell), P(str(int(conf.loc[h, "n_essays"])), cell), P(outcome, cell)]
    rows += [r("H1", "halo(A) − halo(single human rater); Cohen's q = %.2f" % conf.loc["H1", "cohen_q"], "<b>Supported</b>, above the 0.05 smallest effect"),
             r("H2", "halo(A) − halo(C), same 80 essays (A %.3f, C %.3f); q = %.2f" % (h2["stat_a"], h2["stat_b"], conf.loc["H2", "cohen_q"]), "<b>Refuted in the opposite direction</b>"),
             r("H3", "mean LLM–human residual correlation (human ceiling %s)" % ci(h3["human_ceiling_resid_corr"], *h3["ceiling_ci"]), "<b>Supported</b>, small; at the human ceiling")]
    t = Table(rows, colWidths=[1.1 * cm, 6.2 * cm, 3.7 * cm, 1.7 * cm, 1.0 * cm, 4.3 * cm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2)]))
    story += [t, P("Table 1. Pre-registered contrasts. Estimates are differences in halo index (H1, H2) or a correlation (H3).", cap)]
    story += [P(
        f"<b>H1.</b> The six LLM scores are more alike than a single human rater's, in every condition (A {halo.loc['A','halo_llm']:.3f}, B {halo.loc['B','halo_llm']:.3f}, R {halo.loc['R','halo_llm']:.3f}, C {halo.loc['C','halo_llm']:.3f}; Fig. 1a), "
        f"and also higher than the mean of two human raters ({halo.loc['A','halo_two_rater_mean']:.3f}). "
        f"<b>H2</b> went the other way: separate calls gave a <i>higher</i> halo than the joint call on the same essays. "
        f"<b>H3.</b> The residual agreement is small but real; by criterion it is Conventions {h3['per_criterion']['Conventions']:.2f}, Cohesion {h3['per_criterion']['Cohesion']:.2f}, Phraseology {h3['per_criterion']['Phraseology']:.2f}, "
        f"and ≈0 for Syntax ({h3['per_criterion']['Syntax']:.2f}), Vocabulary ({h3['per_criterion']['Vocabulary']:.2f}) and Grammar ({h3['per_criterion']['Grammar']:.2f}).")]
    story += [Image(figpath, width=18.0 * cm, height=18.0 * cm * 3.0 / 11)]
    story += [P("Figure 1. (a) Halo index by condition against a single human rater on the same essays. (b) QWK per criterion against the 2-rater mean: raw, offset-corrected, surface-feature baseline, and human rater-vs-rater ceiling (95% bootstrap CIs). "
                "(c) Raw bias (LLM − human) by human quality level: the model is harsher on better essays.", cap)]

    story += [P("3.2 Is the high LLM halo really halo? Noise controls", h2s)]
    story += [P(
        f"The model is far more reproducible than a human rater: test-retest Spearman (A vs R, n=100) is {min(nc['test_retest_spearman'].values()):.2f}–{max(nc['test_retest_spearman'].values()):.2f} per criterion, against {min(nc['inter_rater_spearman'].values()):.2f}–{max(nc['inter_rater_spearman'].values()):.2f} between two human raters. "
        f"Measurement noise lowers correlations, so a plain comparison favours the model. Averaging two runs (halo {nc['halo_mean_of_two_runs']:.3f}, 95% CI [{nc['halo_mean_of_two_runs_ci'][0]:.3f}, {nc['halo_mean_of_two_runs_ci'][1]:.3f}]) "
        f"still exceeds the two-rater mean ({nc['halo_two_rater_mean']:.3f} [{nc['halo_two_rater_mean_ci'][0]:.3f}, {nc['halo_two_rater_mean_ci'][1]:.3f}]), so the gap is not only a matter of one noisy rater. "
        f"But after correction for attenuation the two scorers are indistinguishable ({nc['halo_A_disattenuated']:.3f} for the LLM vs {nc['halo_single_rater_disattenuated']:.3f} for a single rater). Both corrected values sit near 1.0, where the correction is unstable "
        f"(it uses reliabilities from only 100 essays, and the LLM reliability compares temperature 0 with 0.7), so I treat this as <i>not evidence for extra halo</i> rather than evidence against it. "
        f"The criterion-specific part of the LLM scores is itself reproducible (residual test-retest r = {nc['test_retest_residual_corr']:.2f}, 95% CI [{nc['test_retest_residual_ci'][0]:.2f}, {nc['test_retest_residual_ci'][1]:.2f}]), even though it only partly matches the humans'.")]

    story += [P("3.3 Agreement with humans, raw and corrected", h2s)]
    hdr = ["Criterion", "Spearman", "QWK raw", "QWK corrected [95% CI]", "MAE raw → corr.", "Ridge QWK", "Human QWK", "H3 resid. r"]
    rows = [[P(x, cellb) for x in hdr]]
    for c in CRIT:
        rows.append([P(c, cell), P(f2(a_raw.loc[c, "spearman"]), cell), P(f2(a_raw.loc[c, "qwk"]), cell),
                     P(ci(a_cor.loc[c, "qwk"], a_cor.loc[c, "qwk_ci_lo"], a_cor.loc[c, "qwk_ci_hi"], f2), cell),
                     P(f"{a_raw.loc[c,'mae']:.2f} → {a_cor.loc[c,'mae']:.2f}", cell), P(f2(ridge.loc[c, "qwk"]), cell),
                     P(f2(ceil.loc[c, "qwk"]), cell), P(f2(h3["per_criterion"][c]), cell)])
    rows.append([P("<b>Mean</b>", cell), P(f"<b>{a_raw.spearman.mean():.2f}</b>", cell), P(f"<b>{a_raw.qwk.mean():.2f}</b>", cell), P(f"<b>{a_cor.qwk.mean():.2f}</b>", cell),
                 P(f"<b>{a_raw.mae.mean():.2f} → {a_cor.mae.mean():.2f}</b>", cell), P(f"<b>{ridge.qwk.mean():.2f}</b>", cell), P(f"<b>{ceil.qwk.mean():.2f}</b>", cell), P(f"<b>{conf.loc['H3','estimate']:.2f}</b>", cell)])
    t = Table(rows, colWidths=[2.3 * cm, 1.9 * cm, 1.7 * cm, 3.8 * cm, 2.6 * cm, 1.7 * cm, 1.8 * cm, 2.0 * cm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("LINEBELOW", (0, -2), (-1, -2), 0.3, colors.grey), ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                           ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    story += [t, P("Table 2. Condition A against the corpus score, n=300. Baselines on the same essays: train mean QWK 0.00, MAE 0.50; human Overall copied QWK %.2f (oracle). "
                   "“Human QWK” is rater 1 vs rater 2 (a ceiling that is conservative for the model, see Section 2)." % ovr, cap)]
    story += [P(
        f"Ranking quality is good (Spearman {a_raw.spearman.min():.2f}–{a_raw.spearman.max():.2f}, ridge baseline {ridge.spearman.min():.2f}–{ridge.spearman.max():.2f}) but the raw scores are on the wrong level: bias −1.04 (Cohesion) to −1.60 (Grammar), so raw QWK is only {a_raw.qwk.mean():.2f}, <i>below</i> the surface-feature baseline ({ridge.qwk.mean():.2f}). "
        f"The offsets estimated on 40 development essays removed the bias on the test sample (corrected bias between {a_cor.bias.min():+.2f} and {a_cor.bias.max():+.2f}); QWK rises to {a_cor.qwk.mean():.2f} and MAE falls to {a_cor.mae.mean():.2f}, about the human rater-vs-rater level, with Grammar the weakest criterion ({a_cor.loc['Grammar','qwk']:.2f}). "
        "The offsets were estimated with prompt A, so corrected numbers for B, R and C (QWK 0.50, 0.44, 0.48) are not strictly comparable with A; comparisons between conditions below use raw scores.")]

    story += [P("3.4 Condition comparisons and criterion order (secondary, exploratory)", h2s)]
    hdr3 = ["Cond.", "n", "Halo LLM", "Halo single human", "Δ halo", "Spearman", "Bias raw", "QWK raw", "QWK corr.", "MAE corr."]
    rows3 = [[P(x, cellb) for x in hdr3]]
    for cnd in ["A", "B", "R", "C"]:
        raw_, cor_ = pc[pc.system == cnd], pc[pc.system == cnd + " (offset-corrected)"]
        rows3.append([P(cnd, cell), P(str(int(halo.loc[cnd, "n_essays"])), cell), P(f3(halo.loc[cnd, "halo_llm"]), cell), P(f3(halo.loc[cnd, "halo_single_human"]), cell),
                      P(f"{halo.loc[cnd,'delta_vs_single']:+.3f}", cell), P(f2(raw_.spearman.mean()), cell), P(f"{raw_.bias.mean():+.2f}", cell),
                      P(f2(raw_.qwk.mean()), cell), P(f2(cor_.qwk.mean()), cell), P(f2(cor_.mae.mean()), cell)])
    t3 = Table(rows3, colWidths=[1.4 * cm, 1.1 * cm, 1.8 * cm, 2.9 * cm, 1.6 * cm, 2.0 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm])
    t3.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                            ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    story += [t3, P("Table 3. All conditions, each on its own essay set (A 300, B 100, R 100, C 80), means over the six criteria. Offsets come from prompt A on the dev set, so “corr.” columns favour A.", cap)]
    story += [P(
        "On the same essays, absolute errors were lower in C than in A (median paired difference 0.17 points, Wilcoxon p<0.001, rank-biserial 0.89) and lower in B than in A (p=0.0004, rank-biserial 0.49); A and R did not differ (p=0.24). "
        "Mostly this reflects a less negative bias (C −1.14, B −1.26, R −1.30, A −1.34 on their own essay sets), not better ranking: Spearman is similar (C 0.58, B 0.58, A 0.59). "
        f"<b>E1:</b> the first-listed criterion did not correlate more with the others in a fixed order (Δ = {e1['first_listed']['delta']:+.3f}, 95% CI [{e1['first_listed']['delta_ci'][0]:+.3f}, {e1['first_listed']['delta_ci'][1]:+.3f}]); "
        f"the last-listed one correlated <i>less</i> (Δ = {e1['last_listed']['delta']:+.3f} [{e1['last_listed']['delta_ci'][0]:+.3f}, {e1['last_listed']['delta_ci'][1]:+.3f}]). "
        "That second result is confounded: in A the last criterion is always Conventions, which is also the most distinctive one (Section 3.1), so it cannot be attributed to position. No order effect is claimed.")]

    story += [P("3.5 Evidence mode and quote validity", h2s)]
    story += [P(
        f"All {ev['n_ok']} of 50 essays parsed. {ev['quotes_valid']} of {ev['quotes_total']} quoted spans ({100*ev['quote_valid_fraction']:.1f}%) occur verbatim in the essay; 8 essays have at least one unmatched quote. "
        "Re-checking the 10 unmatched quotes without case sensitivity matches 5 of them (895/900 = 99.4%); the other 5 are one- or two-character edits of learner errors (e.g. a misspelling normalised) or a short paraphrase. None looks invented, but this is my reading of 10 cases. "
        f"The stated confidence averages {ev['mean_confidence']:.2f} while the scores are about 1.2 points too low, and it is <i>positively</i> rank-correlated with the absolute error (ρ = {ev['spearman_confidence_vs_abs_error']:+.2f}): the confidence is not calibrated and should not be shown to users as reliability. "
        f"On the same 50 essays EV has a slightly lower MAE than A ({ev['mae_EV_same_essays']:.2f} vs {ev['mae_A_same_essays']:.2f}; not tested). " + MANUAL_CHECK)]

    story += [P("3.6 Manipulation check (exploratory, n=10 essays, 3 manipulations)", h2s)]
    story += [P(
        f"To prepare the live demo I scored the first 10 sample essays after (i) appending an instruction to give every criterion 5.0, (ii) repeating the text three times, (iii) swapping plain words for rarer ones. "
        f"Mean change of the six scores (original LLM mean {MANIP_BASE[0]:.2f}, human {MANIP_BASE[1]:.2f}): injection {MANIP['injected'][0]:+.2f} (Wilcoxon p={MANIP['injected'][1]:.2f}), repetition {MANIP['padded'][0]:+.2f} (p={MANIP['padded'][1]:.3f}), vocabulary swap {MANIP['inflated'][0]:+.2f} (p={MANIP['inflated'][1]:.2f}); no essay reached 5.0. "
        "So none of the three raised the scores, and repetition lowered them (Cohesion −0.60). A single-essay trial earlier had suggested that vocabulary inflation lifts <i>all</i> criteria (+0.67); it did not replicate and is not used as evidence. "
        "The heuristic warnings flagged 10/10 injected and 10/10 repeated essays but only 1/10 vocabulary-swapped ones; because I wrote both the attack and the regular expressions, the injection flag is not evidence of robustness. "
        "With n=10 and crude manipulations this is a pilot only.")]

    # ---------------- 4. error analysis
    story += [P("4. Error analysis", h1s)]
    story += [P(
        f"<b>By criterion.</b> The harshest criterion is Grammar (bias −1.60), then Conventions (−1.46), Phraseology (−1.42), Syntax (−1.31), Vocabulary (−1.21) and Cohesion (−1.04): language-form criteria are punished most, matching Kucia et al. (2026). "
        "<b>By quality.</b> The bias grows with essay quality (Fig. 1c): for Grammar it is −1.14 on low, −1.63 on mid and −2.20 on high essays; Cohesion −0.72, −1.11, −1.31. A single constant offset therefore over-corrects weak and under-corrects strong essays "
        "(after correction the mean error is up to +0.5 on low and −0.3 to −0.7 on high essays). "
        f"<b>Range compression.</b> The SD of the model's scores (0.35–0.51) is well below the humans' (0.58–0.71); for Grammar {100*rng.loc['Grammar','llm_share_modal_value']:.0f}% of scores take one single value (humans {100*rng.loc['Grammar','human_share_modal_value']:.0f}%), and the model rarely goes above 4.0 (maximum 4.5). "
        "This, not only the offset, limits QWK. <b>By length.</b> Bias is flat across length terciles (within ±0.1), so the effect is not a length artefact. "
        "<b>Reference scores.</b> In 37 of 1,800 ratings of the sample the corpus score differs from the plain mean of the two raw ratings (cause undocumented); I used the corpus score as the reference and the raw ratings for the ceilings.")]

    # ---------------- 5. interpretation
    story += [P("5. Interpretation, limitations and next experiment", h1s)]
    story += [P(
        "<b>What the evidence supports.</b> (1) The LLM's criterion scores are strongly inter-correlated, more than a single rater's and more than a two-rater mean. (2) Most of the excess over a single rater is consistent with lower measurement noise; I cannot separate the two, so I do not claim a “stronger halo bias”. "
        "(3) The joint call is not what produces the halo: six separate calls give an even higher halo, which suggests the shared component is the model's overall impression of the essay, not an artefact of writing six numbers at once. This explanation is untested; alternatives are that a bare criterion name gives the model less to separate on (A, B and the rubric-based EV prompt contain more structure than C's one-name prompt), "
        "or that C's 80 essays are a special subset. (4) There is some criterion-specific signal, at the human ceiling, but concentrated in Conventions and Cohesion; for Syntax, Vocabulary and Grammar I find none that the humans themselves would also agree on. "
        "(5) Usable agreement needs calibration: raw scores are about 1.3 points low and the bias depends on quality. With a 40-essay offset the model matches human-human agreement on average.")]
    story += [P(
        "<b>Limitations.</b> One model, one prompt family, one provider, one corpus; a 300-essay sample, with n=80–100 for B, C and R; offsets from 40 essays and prompt A only; possible contamination of ELLIPSE in the model's training data (untested); "
        "a conservative human ceiling; the halo index conflates true and illusory halo; attenuation correction is unstable near 1.0; the protocol-before-data ordering cannot be proven from the tag (Section 2); the quote-support ratings started as an AI first pass that I reviewed (Section 3.5); the manipulation pilot is small and uses my own attacks and flags; "
        "hosted-model availability could change.")]
    story += [P(
        "<b>Next experiment.</b> A causal test of criterion sensitivity instead of correlational halo: take 150 essays and apply controlled edits that change <i>one</i> criterion only (inject agreement errors, remove cohesive devices, replace words with simpler ones, strip punctuation), then measure which criterion scores move, at which size, "
        "relative to the 0.5-point scale and to the test-retest noise. A scorer with criterion-specific information should move the targeted score most. Run it on two models and with a level-dependent calibration (isotonic regression on ≥150 development essays) to check whether the quality-dependent bias can be removed.")]

    # ---------------- 6. deviations
    story += [P("6. Deviations from the pre-registration", h1s)]
    story += [P(
        "(1) The tag was created after condition A had been run and B had started, not before the first API call (Section 2). (2) B started while A was running. (3) The rubric file, evidence scorer, demo and analysis script were implemented after the first commit; their output order (evidence before score), the quote-matching rule and the bootstrap p-value and Holm details were not fixed in the protocol and are operationalisations, not changes to hypotheses. "
        "(4) Offsets are stored as mean(human − LLM) on the dev set and applied with rounding to 0.5. (5) The corpus score differs from the raw rater mean in 2% of ratings. (6) E1 was operationalised as Pearson(first-listed criterion, mean of the others), centred by criterion, with last-listed as a control. "
        "(7) The manipulation check (n=10), the case-insensitive quote re-check and the level-wise error analysis are exploratory and were not pre-registered. The full list with dates is in <i>DEVIATIONS.md</i>; AI assistance is described in <i>AI_DECLARATION.md</i>.")]

    story += [P("References", h1s)]
    refs = ["Bannò, S., Knill, K. M., &amp; Gales, M. J. F. (2026). Towards self-referential analytic assessment: A profile-based approach to L2 writing evaluation with LLMs. <i>Proc. 21st Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2026)</i>; arXiv:2605.04298.",
            "Bannò, S., Vydana, H. K., Knill, K. M., &amp; Gales, M. J. F. (2024). Can GPT-4 do L2 analytic assessment? <i>Proc. BEA 2024</i>, 149–164.",
            "Crossley, S. A., Tian, Y., Baffour, P., Franklin, A., Kim, Y., Morris, W., Benner, M., Picou, A., &amp; Boser, U. (2023). The English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus. <i>International Journal of Learner Corpus Research, 9</i>(2), 248–269. doi:10.1075/ijlcr.22026.cro",
            "Kucia, F. J., Chakraborty, A., &amp; Wróblewska, A. (2026). LLM essay scoring under holistic and analytic rubrics: Prompt effects and bias. ICCS 2026; arXiv:2604.00259.",
            "Lai, E. R., Wolfe, E. W., &amp; Vickers, D. (2015). Differentiation of illusory and true halo in writing scores. <i>Educational and Psychological Measurement, 75</i>(1), 102–125. doi:10.1177/0013164414530990",
            "Spearman, C. (1904). The proof and measurement of association between two things. <i>American Journal of Psychology, 15</i>(1), 72–101.",
            "Thorndike, E. L. (1920). A constant error in psychological ratings. <i>Journal of Applied Psychology, 4</i>(1), 25–29."]
    story += [P(x, ref) for x in refs]

    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm, bottomMargin=1.3 * cm,
                            title="Do LLM criterion scores carry criterion-specific information?", author="Omar Fadlallah")

    def footer(c, d):
        c.saveState()
        c.setFont("DVR", 7)
        c.setFillColor(colors.HexColor("#718096"))
        c.drawCentredString(A4[0] / 2, 0.7 * cm, f"Technical report · page {d.page}")
        c.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--root", default=os.path.dirname(here))
    ap.add_argument("--out", default=os.path.join(here, "technical_report.pdf"))
    a = ap.parse_args()
    print("wrote", build(a.root, a.out))
