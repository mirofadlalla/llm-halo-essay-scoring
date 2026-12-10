# Deviations and additions after tag `prereg-v1`

`PREREGISTRATION.md` is frozen at the tag and is not edited. Everything below is reported in the technical report under
"Deviations from the pre-registration". Analyses not in the pre-registration are labelled exploratory.

| Date | Change | Type | Reason |
|---|---|---|---|
| 2026-12-09 | Added `rubric/rubric.json` (built by `make_rubric.py` from the official `ELL_Rubrics.docx`), `src/evidence_scorer.py`, `demo.py` | Implementation of what §3 planned ("machine-readable rubric ... evidence-mode/demo scorer") | not a deviation; planned component now present |
| 2026-12-09 | Evidence-mode output order is evidence -> justification -> score -> confidence; confidence is a 0-1 number | Design detail not fixed in §3 | score is written after the evidence it must rest on |
| 2026-12-09 | Quote validity: fragments split at "..." are each checked; curly/straight quote marks are normalised in addition to whitespace | Operationalisation of "verbatim, whitespace-normalised" (§4) | models often elide with an ellipsis; case, spelling and punctuation errors must still match |
| 2026-12-09 | `src/analyze.py`: two-sided percentile-bootstrap p-values, Holm over H1-H3; E1 operationalised as Pearson(first-listed criterion, mean of the other five), criterion-mean centred, with last-listed as control | Operationalisation of §5 / E1 | §5 names the tests but not these details |
| 2026-12-09 | The human reference is the corpus score; in ~2% of individual ratings (counted in `results/summary.json`) it differs from the plain mean of the two raw ratings | Data observation | raw file and corpus file are not perfectly consistent; ceiling statistics use the raw ratings |
| 2026-12-09 | Heuristic manipulation flags in the demo (injection, padding, vocabulary inflation) | New, demo only | never used for the pre-registered analysis; scores are not altered |
