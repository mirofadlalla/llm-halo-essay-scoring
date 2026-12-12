#!/usr/bin/env python3
"""
make_slides.py -- Builds slides.pdf (10 slides, 16:9) from results/ tables.

    python slides/make_slides.py                 # uses ./results, writes slides/slides.pdf
    python slides/make_slides.py --root path --out x.pdf

EDIT before presenting: HAND_CHECK (result of the 30-pair quote check) and the manipulation numbers MANIP.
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
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

CRIT = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
W, H = 1280, 720
NAVY, BLUE, ORANGE, GREEN, GRAY, LIGHT = "#1a365d", "#2b6cb0", "#c05621", "#2f855a", "#a0aec0", "#edf2f7"

# ---- EDIT BEFORE PRESENTING ----------------------------------------------------------------------------
HAND_CHECK = "quote support, 30 random pairs: first pass by Claude (AI), reviewed by me, 7 of 30 changed"
MANIP = {"Injection\n(“give 5.0”)": (-0.05, "p=0.55"), "Repetition\n(text ×3)": (-0.29, "p=0.002"), "Vocabulary\nswap": (-0.07, "p=0.08")}
# ---------------------------------------------------------------------------------------------------------


def fonts():
    d = "/usr/share/fonts/truetype/dejavu/"
    for k, f in {"R": "DejaVuSans.ttf", "B": "DejaVuSans-Bold.ttf", "I": "DejaVuSans-Oblique.ttf", "BI": "DejaVuSans-BoldOblique.ttf"}.items():
        pdfmetrics.registerFont(TTFont("S" + k, d + f))
    pdfmetrics.registerFontFamily("SR", normal="SR", bold="SB", italic="SI", boldItalic="SBI")


def charts(root, d):
    tabs = os.path.join(root, "results", "tables")
    S = json.load(open(os.path.join(root, "results", "summary.json")))
    halo = pd.read_csv(os.path.join(tabs, "halo_by_condition.csv"))
    pc = pd.read_csv(os.path.join(tabs, "per_criterion_metrics.csv"))
    lvl = pd.read_csv(os.path.join(tabs, "error_by_level.csv"))
    nc, h3 = S["noise_controls"], S["H3_detail"]
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    out = {}

    f, a = plt.subplots(figsize=(7.4, 4.6))
    x = np.arange(len(halo))
    a.bar(x - 0.2, halo.halo_llm, 0.38, color=BLUE, label="LLM",
          yerr=[halo.halo_llm - halo.halo_llm_lo, halo.halo_llm_hi - halo.halo_llm], capsize=3)
    a.bar(x + 0.2, halo.halo_single_human, 0.38, color=GRAY, label="single human rater",
          yerr=[halo.halo_single_human - halo.single_lo, halo.single_hi - halo.halo_single_human], capsize=3)
    a.scatter(x + 0.2, halo.halo_two_rater_mean, marker="_", s=900, color="k", zorder=5, label="mean of two raters")
    a.set_xticks(x, [f"{c}\nn={n}" for c, n in zip(halo.condition, halo.n_essays)])
    a.set_ylim(0, 1.12)
    a.set_ylabel("halo index (mean pairwise Spearman)")
    a.legend(loc="upper left", ncol=3, fontsize=10.5, frameon=False)
    f.tight_layout()
    out["halo"] = os.path.join(d, "c_halo.png")
    f.savefig(out["halo"], dpi=170)
    plt.close(f)

    f, a = plt.subplots(figsize=(6.2, 4.2))
    x = np.arange(6)
    a.bar(x - 0.2, [nc["test_retest_spearman"][c] for c in CRIT], 0.38, color=BLUE, label="LLM: run vs run")
    a.bar(x + 0.2, [nc["inter_rater_spearman"][c] for c in CRIT], 0.38, color=GRAY, label="humans: rater vs rater")
    a.set_xticks(x, [c[:5] + "." for c in CRIT], fontsize=11)
    a.set_ylim(0, 1)
    a.set_ylabel("reliability (Spearman, n=100)")
    a.legend(fontsize=10.5, frameon=False, loc="upper right")
    f.tight_layout()
    out["rel"] = os.path.join(d, "c_rel.png")
    f.savefig(out["rel"], dpi=170)
    plt.close(f)

    f, a = plt.subplots(figsize=(6.2, 4.2))
    v = [h3["per_criterion"][c] for c in CRIT]
    a.bar(x, v, 0.6, color=[BLUE if q > 0.1 else GRAY for q in v])
    lo, hi = h3["ceiling_ci"]
    a.axhspan(lo, hi, color=GREEN, alpha=0.18)
    a.axhline(h3["human_ceiling_resid_corr"], color=GREEN, lw=1.6)
    a.text(2.5, hi + 0.012, "human–human ceiling 0.138", color=GREEN, ha="center", fontsize=10.5)
    a.set_xticks(x, [c[:5] + "." for c in CRIT], fontsize=11)
    a.set_ylabel("LLM–human residual correlation")
    f.tight_layout()
    out["h3"] = os.path.join(d, "c_h3.png")
    f.savefig(out["h3"], dpi=170)
    plt.close(f)

    f, a = plt.subplots(figsize=(7.6, 4.3))
    systems = [("A", "LLM raw", ORANGE), ("A (offset-corrected)", "LLM + dev-set offset", BLUE),
               ("baseline: ridge on surface features", "surface-feature ridge", "#718096"), ("ceiling: rater 1 vs rater 2", "human vs human", GREEN)]
    w = 0.2
    for k, (s, lab, col) in enumerate(systems):
        t = pc[pc.system == s].set_index("criterion").loc[CRIT]
        a.bar(x + (k - 1.5) * w, t.qwk, w, color=col, label=lab, yerr=[t.qwk - t.qwk_ci_lo, t.qwk_ci_hi - t.qwk], capsize=2, error_kw={"lw": 0.9})
    a.set_xticks(x, [c[:6] + "." if len(c) > 9 else c for c in CRIT], fontsize=11)
    a.set_ylim(0, 1.05)
    a.set_ylabel("QWK vs corpus score (n=300)")
    a.legend(ncol=2, fontsize=10, frameon=False, loc="upper left")
    f.tight_layout()
    out["qwk"] = os.path.join(d, "c_qwk.png")
    f.savefig(out["qwk"], dpi=170)
    plt.close(f)

    f, a = plt.subplots(figsize=(4.9, 4.3))
    order = ["low (<=2.5)", "mid (3.0-3.5)", "high (>=4.0)"]
    for cr in CRIT:
        t = lvl[lvl.criterion == cr].set_index("human_overall_level").loc[order]
        a.plot(["low", "mid", "high"], t.bias, marker="o", lw=1.6, label=cr, ms=4)
    a.axhline(0, color="k", lw=0.6)
    a.set_ylabel("raw bias (LLM − human)")
    a.set_xlabel("human quality level")
    a.legend(fontsize=9, frameon=False, ncol=2, loc="lower left")
    f.tight_layout()
    out["lvl"] = os.path.join(d, "c_lvl.png")
    f.savefig(out["lvl"], dpi=170)
    plt.close(f)

    f, a = plt.subplots(figsize=(5.6, 4.0))
    names = list(MANIP)
    vals = [MANIP[k][0] for k in names]
    a.bar(range(3), vals, 0.55, color=[GRAY, ORANGE, GRAY])
    for i, k in enumerate(names):
        a.text(i, vals[i] - 0.025, MANIP[k][1], ha="center", va="top", fontsize=11)
    a.axhline(0, color="k", lw=0.6)
    a.set_ylim(-0.42, 0.18)
    a.set_xticks(range(3), names, fontsize=10.5)
    a.set_ylabel("mean change of six scores")
    f.tight_layout()
    out["manip"] = os.path.join(d, "c_manip.png")
    f.savefig(out["manip"], dpi=170)
    plt.close(f)
    return out, S, halo, pc


class Deck:
    def __init__(self, path):
        self.c = canvas.Canvas(path, pagesize=(W, H))
        self.n = 0
        self.total = 10
        self.st = {
            "body": ParagraphStyle("b", fontName="SR", fontSize=20, leading=27, textColor=colors.HexColor("#1a202c")),
            "mid": ParagraphStyle("m", fontName="SR", fontSize=17.5, leading=24, textColor=colors.HexColor("#1a202c")),
            "small": ParagraphStyle("s", fontName="SR", fontSize=15.5, leading=21, textColor=colors.HexColor("#2d3748")),
            "tiny": ParagraphStyle("t", fontName="SR", fontSize=13, leading=17.5, textColor=colors.HexColor("#4a5568")),
        }

    def slide(self, title, kicker=None):
        if self.n:
            self.c.showPage()
        self.n += 1
        c = self.c
        c.setFillColor(colors.white)
        c.rect(0, 0, W, H, fill=1, stroke=0)
        c.setFillColor(colors.HexColor(NAVY))
        c.rect(0, H - 8, W, 8, fill=1, stroke=0)
        c.setFont("SB", 31)
        c.setFillColor(colors.HexColor(NAVY))
        c.drawString(54, H - 66, title)
        if kicker:
            c.setFont("SR", 17)
            c.setFillColor(colors.HexColor("#4a5568"))
            c.drawString(54, H - 96, kicker)
        c.setFont("SR", 12)
        c.setFillColor(colors.HexColor("#a0aec0"))
        c.drawRightString(W - 40, 22, f"{self.n} / {self.total}")
        c.drawString(54, 22, "Do LLM criterion scores carry criterion-specific information?")

    def para(self, text, x, ytop, w, style="body"):
        p = Paragraph(text, self.st[style] if isinstance(style, str) else style)
        _, h = p.wrap(w, 2000)
        p.drawOn(self.c, x, ytop - h)
        return h

    def box(self, x, y, w, h, fill=LIGHT, stroke=None, r=10):
        self.c.setFillColor(colors.HexColor(fill))
        if stroke:
            self.c.setStrokeColor(colors.HexColor(stroke))
            self.c.setLineWidth(1.5)
        self.c.roundRect(x, y, w, h, r, fill=1, stroke=1 if stroke else 0)

    def img(self, path, x, y, w):
        from PIL import Image
        iw, ih = Image.open(path).size
        h = w * ih / iw
        self.c.drawImage(path, x, y, width=w, height=h)
        return h

    def big(self, text, x, y, size=44, color=BLUE, align="l"):
        self.c.setFont("SB", size)
        self.c.setFillColor(colors.HexColor(color))
        (self.c.drawString if align == "l" else self.c.drawCentredString)(x, y, text)

    def save(self):
        self.c.showPage()
        self.c.save()


def build(root, out):
    fonts()
    d = os.path.join(os.path.dirname(out) or ".", "_charts")
    os.makedirs(d, exist_ok=True)
    ch, S, halo, pc = charts(root, d)
    nc, h3, ev, h2 = S["noise_controls"], S["H3_detail"], S["evidence_mode"], S["H2_detail"]
    conf = {r["hypothesis"]: r for r in S["confirmatory"]}
    A = lambda s: pc[pc.system == s].set_index("criterion").loc[CRIT]  # noqa: E731
    a_raw, a_cor, ceil, ridge = A("A"), A("A (offset-corrected)"), A("ceiling: rater 1 vs rater 2"), A("baseline: ridge on surface features")
    k = Deck(out)
    c = k.c

    # 1 -------------------------------------------------------------------------------------------------
    k.slide("")
    c.setFillColor(colors.HexColor(NAVY))
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(colors.white)
    k.para("Do LLM criterion scores carry criterion-specific information — or one general impression?",
           70, H - 120, 1100, ParagraphStyle("t1", fontName="SB", fontSize=48, leading=58, textColor=colors.white))
    k.para("A pre-registered halo analysis of rubric-based essay scoring on the ELLIPSE corpus",
           70, H - 345, 1100, ParagraphStyle("t2", fontName="SR", fontSize=24, leading=31, textColor=colors.HexColor("#bee3f8")))
    k.para("Research question 2 — can LLMs tell the criteria apart?<br/>300 held-out essays · qwen/qwen3.8-27b (open weights, Groq free tier) · five conditions · bootstrap CIs",
           70, H - 440, 1100, ParagraphStyle("t3", fontName="SR", fontSize=19, leading=27, textColor=colors.HexColor("#e2e8f0")))
    k.para("Omar Fadlallah · December 2026", 70, 90, 800, ParagraphStyle("t4", fontName="SR", fontSize=18, textColor=colors.HexColor("#a0aec0")))

    # 2 -------------------------------------------------------------------------------------------------
    k.slide("Question and hypotheses", "Why it matters, what is known, what I predicted before looking")
    y = H - 130
    for t_ in ["<b>Why.</b> Criterion scores are sold as diagnostic feedback. If six scores are one impression repeated six times, they cannot diagnose anything.",
               "<b>Known.</b> Halo (Thorndike, 1920); true vs illusory halo in writing scores (Lai et al., 2015). Holistic LLM prompts track analytic scores as well as aspect prompts (Bannò et al., 2026). On ELLIPSE, LLMs are too harsh on form criteria and offsets can be learned from small sets (Kucia et al., 2026).",
               "<b>Gap.</b> To my (limited) search: no comparison with a <i>single human rater</i> on ELLIPSE, no joint-vs-separate calls, no test of what survives after removing the shared impression."]:
        y -= k.para(t_, 54, y, 530, "mid") + 22
    rows = [("H1", "LLM halo index &gt; single human rater", "refuted if CI includes 0 or lies below"),
            ("H2", "six separate calls give lower halo than one joint call", "refuted if CI includes 0 or lies below"),
            ("H3", "residuals (score − mean of other five) correlate with human residuals, weakly", "CI includes 0 → inconclusive"),
            ("E1", "first-listed criterion correlates more with the rest in fixed order (exploratory)", "no decision rule")]
    y = H - 135
    for tag, txt, ref in rows:
        k.box(610, y - 112, 616, 112)
        k.big(tag, 628, y - 48, 30, NAVY)
        k.para(txt, 700, y - 14, 508, ParagraphStyle("hh", fontName="SB", fontSize=16.5, leading=21))
        k.para(ref, 700, y - 76, 508, "tiny")
        y -= 128

    # 3 -------------------------------------------------------------------------------------------------
    k.slide("Design: one factor varies, everything else fixed", "Frozen sample, one model, one rubric text, one parser")
    k.box(54, H - 300, 520, 180)
    k.para("<b>ELLIPSE</b> 6,482 essays, 6 criteria, 1.0–5.0 (two raters)<br/><b>Held out:</b> official test split 2,571 (39.7%)<br/><b>Evaluation:</b> frozen stratified sample of <b>300</b> (low 79 / mid 171 / high 50; seed 42; SHA-256 committed)<br/><b>Dev:</b> 40 train essays — model choice and bias offsets only", 72, H - 135, 490, "small")
    k.box(54, H - 460, 520, 140)
    k.para("<b>Model:</b> qwen/qwen3.8-27b via Groq (open weights, free). Best of 3 open models on dev (Spearman 0.56). Temperature 0, JSON output, up to 2 retries (0 parse failures).<br/><b>Rubric:</b> official ELLIPSE document → rubric.json", 72, H - 330, 490, "small")
    cond = [("A", "one call, six criteria, fixed order", "n=300", BLUE), ("B", "as A, shuffled criterion order", "n=100", BLUE),
            ("C", "six separate calls, one criterion each", "n=80", ORANGE), ("R", "repeat of A at temperature 0.7 (noise control)", "n=100", GRAY),
            ("EV", "evidence mode: full rubric, verbatim quotes, confidence", "n=50", GREEN)]
    y = H - 135
    for tag, txt, n, col in cond:
        k.box(620, y - 82, 606, 82, fill="#ffffff", stroke=col)
        k.big(tag, 640, y - 52, 30, col)
        k.para(txt, 712, y - 14, 420, ParagraphStyle("cc", fontName="SR", fontSize=16.5, leading=22))
        k.para(n, 1130, y - 14, 90, ParagraphStyle("cn", fontName="SB", fontSize=16.5, leading=22, textColor=colors.HexColor(col)))
        y -= 96
    k.para("Baselines: train mean · ridge on surface features · human Overall copied (oracle). Ceiling: rater vs rater.", 54, 80, 1170, "tiny")

    # 4 -------------------------------------------------------------------------------------------------
    k.slide("Provenance: what the pre-registration does and does not prove", "Honest timeline, taken from the call timestamps in scores_*.csv")
    c.setStrokeColor(colors.HexColor(GRAY))
    c.setLineWidth(4)
    c.line(80, 400, 1200, 400)
    ev_ = [(100, "8 Dec", "Protocol drafted<br/>(per its Status section)", NAVY), (300, "8 Dec 22:57–23:30", "Condition A runs", BLUE),
           (480, "8 Dec 23:02", "B starts while<br/>A still running", ORANGE), (680, "9 Dec", "First commit + tag<br/>prereg-v1 (per Status:<br/>before outputs inspected)", ORANGE),
           (900, "9 Dec 10:18–13:18", "R, then C<br/>(all data in)", BLUE), (1120, "after the commit", "Analysis code, EV,<br/>demo, manipulation check", GREEN)]
    for x, t, txt, col in ev_:
        c.setFillColor(colors.HexColor(col))
        c.circle(x, 400, 11, fill=1, stroke=0)
        c.setFont("SB", 14.5)
        c.drawCentredString(x, 430, t)
        k.para(txt, x - 90, 380, 180, ParagraphStyle("tl", fontName="SR", fontSize=14.5, leading=19, alignment=1))
    k.box(54, 100, 1172, 150)
    k.para("<b>The tag alone is not proof</b> that the protocol preceded all data: the commit came after A had run and B had started. What I can show: hypotheses, sample, prompts and analysis plan were fixed in the protocol text; the sample hash is committed; the analysis code was written after collection; every later addition is in <i>DEVIATIONS.md</i>; non-pre-registered analyses are labelled exploratory.", 76, 235, 1130, "mid")

    # 5 -------------------------------------------------------------------------------------------------
    k.slide("Metrics and statistics", "Pre-registered; effect sizes and CIs, not only p-values")
    items = [("Halo index", "mean of the 15 pairwise Spearman correlations of the six criterion scores"),
             ("Reference for H1", "a <b>single</b> human rater (fair for one model run); two-rater mean as secondary"),
             ("Agreement", "Spearman, QWK (scores×2), MAE per criterion vs the corpus score; raw and after a per-criterion offset learned on the 40 dev essays"),
             ("Inference", "paired bootstrap over essays: 10,000 resamples, seed 2026, same indices in all conditions · Holm over H1–H3 · Cohen's q · smallest effect of interest 0.05"),
             ("Noise control", "test-retest (A vs R), mean of two runs, correction for attenuation (Spearman, 1904)"),
             ("Ceiling and baselines", "rater 1 vs rater 2 (conservative: single vs single, model is vs a two-rater mean) · train mean · ridge on surface features · oracle Overall copied")]
    y = H - 135
    for a_, b_ in items:
        k.para(f"<b>{a_}</b>", 54, y, 250, ParagraphStyle("mk", fontName="SB", fontSize=18, leading=24, textColor=colors.HexColor(BLUE)))
        h = k.para(b_, 310, y, 910, "mid")
        y -= max(h, 28) + 24

    # 6 -------------------------------------------------------------------------------------------------
    k.slide("Result 1 — H1 supported, H2 reversed", "Six separate calls did not reduce the halo; they raised it")
    k.img(ch["halo"], 40, 90, 700)
    k.box(770, 400, 456, 215)
    k.big("+0.207", 794, 560, 50, BLUE)
    k.para(f"H1: LLM halo {halo.loc[0,'halo_llm']:.3f} vs single human {halo.loc[0,'halo_single_human']:.3f}<br/>95% CI [0.166, 0.248] · q = {conf['H1']['cohen_q']:.2f} · Holm p = 0.001", 794, 520, 420, "small")
    k.box(770, 160, 456, 215, fill="#fffaf0", stroke=ORANGE)
    k.big("−0.062", 794, 320, 50, ORANGE)
    k.para(f"H2: joint {h2['stat_a']:.3f} vs separate {h2['stat_b']:.3f}, same 80 essays<br/>95% CI [−0.116, −0.014] · Holm p = 0.012", 794, 280, 420, "small")
    k.para("The halo is not an artefact of writing six numbers at once. Untested explanation: a shared overall impression of the essay.", 770, 140, 456, "tiny")

    # 7 -------------------------------------------------------------------------------------------------
    k.slide("Result 2 — halo, or just less noise?", "And does anything criterion-specific survive once the shared impression is removed?")
    k.img(ch["rel"], 54, 245, 520)
    k.img(ch["h3"], 660, 245, 520)
    k.para(f"<b>The model is more reproducible</b> (run vs run {min(nc['test_retest_spearman'].values()):.2f}–{max(nc['test_retest_spearman'].values()):.2f}; humans {min(nc['inter_rater_spearman'].values()):.2f}–{max(nc['inter_rater_spearman'].values()):.2f}). Noise lowers correlations. Corrected for it, halo is <b>{nc['halo_A_disattenuated']:.3f} (LLM) vs {nc['halo_single_rater_disattenuated']:.3f} (single rater)</b>: the gap vanishes, but both are near 1, so: <i>no evidence of extra halo</i>, not evidence of none.", 54, 235, 560, "small")
    k.para(f"<b>H3 supported, small:</b> mean residual correlation {conf['H3']['estimate']:.3f} [{conf['H3']['ci_lo']:.3f}, {conf['H3']['ci_hi']:.3f}], about the human ceiling (0.138). The signal sits in Conventions, Cohesion and Phraseology; none detectable for Syntax, Vocabulary, Grammar.", 660, 235, 560, "small")

    # 8 -------------------------------------------------------------------------------------------------
    k.slide("Result 3 — calibration decides agreement", "Raw scores sit on the wrong level; with a dev-set offset they match human-human agreement")
    k.img(ch["qwk"], 40, 235, 660)
    k.img(ch["lvl"], 740, 235, 440)
    k.box(54, 36, 1172, 150)
    k.para(f"Raw bias −1.04 (Cohesion) to −1.60 (Grammar): QWK <b>{a_raw.qwk.mean():.2f}</b>, below the surface-feature baseline ({ridge.qwk.mean():.2f}). With offsets learned on 40 dev essays: QWK <b>{a_cor.qwk.mean():.2f}</b>, MAE {a_raw.mae.mean():.2f} → {a_cor.mae.mean():.2f}, about the human rater-vs-rater level ({ceil.qwk.mean():.2f}, a conservative ceiling); Grammar stays weakest ({a_cor.loc['Grammar','qwk']:.2f}). <b>A constant offset is not enough:</b> the bias grows with essay quality (Grammar −1.14 → −2.20) and the score range is compressed (SD 0.35–0.51 vs 0.58–0.71).", 74, 172, 1132, "small")

    # 9 -------------------------------------------------------------------------------------------------
    k.slide("Evidence mode, live demo, manipulation check", "Exploratory results; the demo scores any new essay")
    k.box(54, 100, 560, 500)
    k.para(f"<b>Evidence mode (n=50)</b><br/>• parsed 50/50<br/>• <b>{ev['quotes_valid']}/{ev['quotes_total']} quotes found verbatim ({100*ev['quote_valid_fraction']:.1f}%)</b>; 99.4% ignoring case; the other 5 are 1–2-character edits or a short paraphrase<br/>• stated confidence averages {ev['mean_confidence']:.2f}, but is <b>positively</b> correlated with the error (ρ = {ev['spearman_confidence_vs_abs_error']:+.2f}): not calibrated<br/>• {HAND_CHECK}<br/><br/><b>Demo:</b> python demo.py --file essay.txt · --serve 8000. Quotes are searched in the essay; flags (injection, padding, vocabulary inflation) never change a score.", 76, 580, 520, "mid")
    k.img(ch["manip"], 660, 235, 500)
    k.para("<b>Manipulation check, 10 essays:</b> none of the three raised the scores; no essay reached 5.0; repetition lowered them (Cohesion −0.60). A first single-essay trial (+0.67 for vocabulary inflation) did <b>not</b> replicate. Flags: injection 10/10, repetition 10/10, vocabulary swap 1/10 — I wrote both attacks and flags, so this is not proof of robustness.", 650, 215, 580, "tiny")

    # 10 ------------------------------------------------------------------------------------------------
    k.slide("Failures, limitations, next experiment", None)
    big_ = ParagraphStyle("bg", fontName="SR", fontSize=18, leading=25, textColor=colors.HexColor("#1a202c"))
    k.box(54, 150, 372, 490, fill="#fff5f5", stroke="#e53e3e")
    k.para("<b>What failed or is weaker than it looks</b><br/>• H2 went the opposite way<br/>• H1's gap is largely explained by lower noise<br/>• raw scores unusable (−1.3 points); bias depends on quality<br/>• confidence not calibrated<br/>• the first vocabulary-inflation anecdote did not replicate<br/>• protocol-before-data cannot be proven from the tag", 72, 620, 336, big_)
    k.box(454, 150, 372, 490, fill="#fffaf0", stroke=ORANGE)
    k.para("<b>Limitations</b><br/>• one model, prompt family, provider, corpus<br/>• 300 essays; B, C, R only 80–100<br/>• offsets from 40 essays and prompt A<br/>• contamination of ELLIPSE untested<br/>• conservative human ceiling<br/>• halo index mixes true and illusory halo<br/>• hosted model may change", 472, 620, 336, big_)
    k.box(854, 150, 372, 490, fill="#f0fff4", stroke=GREEN)
    k.para("<b>Next experiment</b><br/>Causal test of criterion sensitivity: 150 essays, controlled edits that change <b>one</b> criterion only (agreement errors, cohesive devices, simpler words, punctuation). Which scores move, how far, relative to the 0.5 scale and the test-retest noise?<br/><br/>Two models; level-dependent calibration (isotonic, ≥150 dev essays).", 872, 620, 336, big_)
    k.save()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--root", default=os.path.dirname(here))
    ap.add_argument("--out", default=os.path.join(here, "slides.pdf"))
    a = ap.parse_args()
    print("wrote", build(a.root, a.out))
