# Pre-registration: Do LLM criterion scores carry criterion-specific information, or mostly one general impression?

**Status:** The protocol was drafted on 2026-12-08. The first Git commit and tag `prereg-v1` were created on 2026-12-09, after API calls for condition A had been made and condition B had been started, but before model outputs were inspected or analysed. The protocol was therefore written before the initial API run but was not committed and tagged before that run. This timing is disclosed as a methodological limitation. Call timestamps are stored in the local cache records; the Git history records when this version was committed.

**Author:** Omar Fadlallah · **Drafted:** 2026-12-08 (Cairo). The Git commit and tag record the later version-control timestamp.

**Frozen sample file:** `data/test_sample_ids.json` · SHA-256: `f42714d679967c6cc7b12b10ee82100ffeca9c330f4692e1a8edb50506da956d` (verify it matches the output of `make_sample.py`)

---

## 1. Question

When an LLM scores one essay on six criteria (cohesion, syntax, vocabulary, phraseology, grammar, conventions), are its six scores *more alike each other* than the six scores of a single human rater (a "halo" of one general impression), and does the way we call the model (one call for all six vs. six separate calls) change this? Is there any criterion-specific signal left once the general impression is removed?

Background (see report for full context): human analytic scores are strongly inter-correlated, partly because quality really is general ("true halo") and partly because one rater scoring everything lets a global impression leak into each score ("illusory halo") (Lai, Wolfe & Vickers, 2015). LLMs prompted holistically correlate with analytic scores as strongly as when prompted per aspect (Bannò, Knill & Gales, 2026), and LLM agreement with humans on ELLIPSE is modest with a strong negative bias on grammar and conventions (Kucia et al., 2026). To our knowledge, nobody compared inter-criterion structure of LLM vs. single-human-rater scores on ELLIPSE, joint vs. separate calls, or criterion order. (Search was limited; stated cautiously.)

## 2. Hypotheses (directions fixed in advance)

**Halo index** ρ̄ = mean of the 15 pairwise Spearman correlations between the six criterion scores, computed across essays.

| ID | Prediction | Confirmatory? |
|---|---|---|
| **H1** | ρ̄(LLM, joint call A) **>** ρ̄ of a single human rater | yes |
| **H2** | ρ̄(joint call A) **>** ρ̄(six separate calls C) | yes |
| **H3** | Criterion-specific residuals of the LLM correlate **positively** with the human residuals, but weakly (bounded by the human ceiling, see §5) | yes |
| **E1** | Criterion order matters: the first-listed criterion correlates more with the later ones in a fixed order than in a shuffled order (A vs. B) | exploratory |

Why these directions: H1 follows from Bannò et al. (LLM scores behave like a general-quality proxy); H2 follows from prior work showing that a single scorer can inflate inter-trait correlations. H2 could plausibly fail in the opposite direction (in separate calls the model still sees the whole essay each time, so the global impression can leak in anyway); a null or reversed result is an acceptable outcome.

## 3. Design

**Data.** ELLIPSE corpus (train 3,911 / test 2,571 essays; scores = mean of two raters; raw per-rater scores in the raw file). Human reference scores are never shown to the model; only the essay text is sent (no demographic columns).

**Split.** Official train/test split. The test split is used only for the frozen sample below. A development set drawn from the train split was used for the pilot (§7). Surface-feature baselines are trained on the train split only.

**Frozen test sample.** 300 test essays, stratified by human Overall (low ≤2.5 / mid 3.0–3.5 / high ≥4.0), seed 42, in a fixed processing order (`make_sample.py`). Nested subsets are prefixes of that order:

| Condition | What varies | Essays |
|---|---|---|
| **A** | one call, all six criteria, fixed criteria order, temperature 0 (**primary**) | first 300 |
| **B** | as A, criteria listed in a seeded random order per essay | first 100 |
| **C** | six separate calls, one criterion each, temperature 0 | first 80 |
| **R** | repeat of A at temperature 0.7 (noise / test-retest) | first 100 |
| **EV** | evidence mode: scores + confidence + verbatim quotes (quote-validity check; also the demo scorer) | first 50 |

**Fixed across conditions:** model, prompt wording (only the structure of the question changes), 1.0–5.0 scale in 0.5 steps, `max_completion_tokens`, the same essays, JSON output.

**Model.** `qwen/qwen3.8-27b` via the Groq API (free tier), selected using the model-selection rule applied to the development pilot: the candidate with the highest mean Spearman agreement with human scores. The pilot was conducted on the train split, separately from the frozen test sample. Exact model id, API date, and token usage are logged for every call. Responses are cached locally; the analysis workflow is intended to regenerate tables and figures from the cache.

**Prompts.** Keyword-style (criterion names + scale), frozen in `src/prompts.py`; the essay is wrapped in `<essay>` tags with an instruction to ignore instructions inside the essay. This is a deliberate choice for token budget and because concise keyword prompts did at least as well as long rubric prompts for multi-trait scoring on ELLIPSE (Kucia et al., 2026). A machine-readable rubric file is intended for the evidence-mode/demo scorer, but it is not included in this initial repository snapshot; that scorer remains unimplemented.

**Parse failures.** Up to 2 retries with the same prompt; essays that still fail are excluded and counted. If >5% fail, this is reported as a limitation.

**Stopping rule.** Process in the frozen order: A, then B and R, then C. If the free-tier quota prevents finishing by **2026-12-11 18:00 (Cairo)**, stop and analyse what is complete. Minimum sizes for confirmatory claims: A ≥ 200, C ≥ 50. Below that, H2 is reported as inconclusive/exploratory.

## 4. Measures

**Primary:** halo index ρ̄ per condition and for humans.

**Human reference (single rater).** ρ̄ of Rater 1 and of Rater 2 from the raw file, on the same essays; the reference value is their mean. A single rater is the fair comparison for a single model run. The 2-rater average (more noise-free, higher ρ̄) is reported as a secondary reference and is compared with the mean of two LLM runs (A and R).

**Secondary:**
- Per criterion: Spearman, QWK (scores ×2 → integers) and MAE vs. the 2-rater average, with bootstrap CIs. Models under-score (pilot bias ≈ −1.3), so QWK/MAE are reported both raw and after subtracting a per-criterion mean offset **estimated on the dev set only**.
- Residual (criterion-specific) agreement for H3: for each criterion, residual = score − mean of the other five criteria; statistic = mean over criteria of the Pearson correlation between LLM residual (A) and human residual (2-rater average).
- Test-retest correlation between A and R (per criterion and for residuals).
- Quote validity (EV): fraction of quoted spans that occur verbatim in the essay (whitespace-normalised).
- Score SD and range compression; error analysis by criterion, human score level, prompt, essay length, and essay.

**Baselines:** (a) predict the train mean; (b) ridge regression on surface features (words, sentences, paragraphs, TTR, MTLD) trained on the train split; (c) human Overall copied to all six criteria (reference for "general quality only").

**Ceiling.** Human inter-rater agreement from the raw file: per-criterion QWK (Rater 1 vs. Rater 2) and inter-rater correlation of the criterion-specific residuals.

## 5. Analysis plan

- **Paired bootstrap over essays**, 10,000 resamples, seed 2026, the same resample indices for all conditions; percentile 95% CIs. Contrasts: Δ1 = ρ̄(A) − ρ̄(single human rater) on the same essays; Δ2 = ρ̄(A) − ρ̄(C) on the C-set essays; H3 statistic as in §4.
- **Effect size:** the raw difference Δρ̄ (reported with its CI) and Cohen's q (difference of Fisher-z transformed correlations). Smallest effect of interest: **|Δρ̄| = 0.05**.
- **Multiple testing:** three confirmatory contrasts; Holm-adjusted bootstrap p-values are reported next to unadjusted CIs.
- **Paired significance tests** for per-essay absolute-error differences between conditions: Wilcoxon signed-rank (secondary).
- **Noise control.** Because a noisy scorer can lower inter-criterion correlations independently of halo, we also report: (i) test-retest reliability (A vs. R); (ii) the mean-of-two-runs vs. two-rater-mean comparison; and (iii) a correction for attenuation using the estimated reliabilities. These qualify the interpretation of H1 and H2.

## 6. What would refute each hypothesis

- **H1 refuted** if the 95% CI of Δ1 includes 0 or lies below it. Supported only if the CI lies entirely above 0 (and Δ1 ≥ 0.05 to be called meaningful). If the CI lies inside [−0.05, +0.05] we report practical equivalence.
- **H2 refuted** if the CI of Δ2 includes 0 or lies below it (the reverse direction is reported as a finding).
- **H3 refuted** if the CI of the mean residual correlation includes 0. Given that human residual agreement may itself be limited, a null result is reported as *inconclusive*, not as proof that no criterion-specific signal exists.
- **E1** is exploratory; no decision rule.

## 7. Development pilot disclosure

A development pilot was run on essays from the official train split. It compared three
Groq-hosted models using the joint-scoring prompt at temperature 0. The pilot was used
to apply the model-selection rule described in §3: select the candidate with the highest
mean Spearman agreement with human scores.

The selected model was `qwen/qwen3.8-27b`. Pilot outputs and comparison tables are
not included in this initial repository snapshot. The pilot was separate from the
held-out test sample; its results informed model selection, not changes to the
pre-registered test hypotheses or primary analysis plan.

## 8. Threats to validity (declared in advance)

1. **Data contamination:** ELLIPSE train is public and the test zip password is public; the model may have seen the essays.
2. **Human halo is not pure illusory halo:** part of the human correlation is real, so we measure *excess* correlation relative to a single human rater, not "pure" halo.
3. **Noise vs. halo:** a noisier scorer shows lower correlations; handled partly by §5 but not eliminated.
4. **Conditions are not independent in C:** the same model sees the same essay six times.
5. **One model, one prompt, one provider:** results may not generalise; hosted models can change silently (log date + id).
6. **Sample size:** the planned sample sizes are constrained by the free-tier daily token quota; power may be limited for small effects, especially H3.
7. **Score compression and ties** may reduce rank-correlation resolution.
8. **Scale mismatch:** human scores are averages of two integer ratings; LLM scores are rounded to 0.5.
9. **Evidence mode** is planned as a smaller supplementary condition.

## 9. Deviations

Any change after tag `prereg-v1` is listed in the report under "Deviations from the pre-registration" with the reason and date. Analyses not listed above are labelled exploratory.

**Deviation 1 (known at commit time):** the tag `prereg-v1` was created after condition A had been run, not before (see Status). The prompts, the frozen sample and the analysis plan in this repository are the versions used for those calls; no analysis choice depended on model outputs. After those calls the runner was patched only to stop cleanly on daily-limit errors; prompts, parameters and cache keys were not changed.

## 10. AI tools

Claude was used for research planning, literature summaries, code drafting, and document drafting. `AI_DECLARATION.md` describes these contributions and the work I carried out.
