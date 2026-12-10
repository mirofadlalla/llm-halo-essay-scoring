# Criterion-Level Essay Scoring and the LLM Halo Effect

A controlled study of whether an LLM's criterion-level essay scores reflect distinct writing dimensions or are driven mainly by a general impression of essay quality.

The study uses the public ELLIPSE corpus and focuses on six analytic criteria: cohesion, syntax, vocabulary, phraseology, grammar, and conventions.

## Research question

When an LLM scores an essay on all six criteria, are its scores more inter-correlated than the scores assigned by an individual human rater? Does this pattern change when the model scores all criteria in one call rather than in separate calls?

The study also examines whether criterion-specific information remains after accounting for an essay's general score profile.

## Motivation

Analytic scores can be correlated for two different reasons: the criteria may genuinely share aspects of writing quality, and a rater's overall impression may influence several criterion scores. This study investigates whether a similar pattern appears in LLM scoring and whether the scoring setup affects it.

The literature review and the hypotheses are documented in [`PREREGISTRATION.md`](PREREGISTRATION.md). The final report will provide the full literature discussion and references.

## Experimental design

The planned conditions vary how the criteria are presented to the same model:

| Condition | Scoring setup |
|---|---|
| A | One call scores all six criteria in a fixed order |
| B | One call scores all six criteria, with criterion order shuffled |
| C | Separate calls score one criterion at a time |
| R | A repeat of the joint condition with a different temperature |
| EV | An evidence-oriented condition planned for quote-validity checks |

The evaluation sample is defined in `data/test_sample_ids.json`. The sample file contains essay identifiers only; the ELLIPSE essays and rater data are not included in this repository.

The protocol specifies the hypotheses, sample design, metrics, statistical tests, stopping rule, and threats to validity. It also records the timing of the initial API execution relative to the first Git commit. See the Status and Deviations sections of [`PREREGISTRATION.md`](PREREGISTRATION.md).

## Model and execution

The scorer under study is `qwen/qwen3.8-27b`, accessed through the Groq API. The model is the object of evaluation, not a coding assistant.

The scripts were developed for local execution and Google Colab. API access requires a Groq API key supplied through the `GROQ_API_KEY` environment variable or Colab Secrets. Never commit API keys or raw API-response caches.

## Repository structure

```text
PREREGISTRATION.md       Research question, hypotheses, design, and analysis plan (frozen at tag prereg-v1)
DEVIATIONS.md            Everything added or operationalised after the tag
AI_DECLARATION.md        AI tools used and the division of contributions
make_sample.py           Reconstructs the stratified evaluation sample
make_rubric.py           Builds rubric/rubric.json from the official ELLIPSE rubric document
dev_pilot.py             Development-set model comparison
demo.py                  Live demo: score a new essay (CLI, stdin, or a small local web page)
Makefile                 make reproduce | analyze | run | collect | test
rubric/                  ELL_Rubrics.docx (official, from the ELLIPSE repository) and rubric.json
src/
  prompts.py              Frozen prompts and parsing for conditions A, B, C, R
  run_conditions.py       API runner and cache-based collection for A, B, R, C
  evidence_scorer.py      Rubric-encoded scorer: score, confidence, verbatim quotes, justification (condition EV, demo)
  analyze.py              Pre-registered analysis + error analysis -> results/tables, figures, SUMMARY.md
  mock_backend.py         Offline stand-in model for tests only (no scientific meaning)
tests/                    Offline unit tests (parsing, quote validation, statistics)
data/test_sample_ids.json Frozen essay identifiers and condition subset sizes
cache/                    Local API-response cache (not committed)
results/                  scores_*.csv are committed; other generated outputs are not
notebooks/                Exploratory human-reference analysis
```

Status: the scorer, the demo and the analysis pipeline are implemented and unit-tested offline. The analysis has so far
only been exercised on synthetic scores; the real model results are produced by running the conditions (see below).

## Setup

Clone the ELLIPSE corpus separately:

```bash
git clone https://github.com/scrosseye/ELLIPSE-Corpus.git
```

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Set `GROQ_API_KEY` in your environment, or add it to Colab Secrets. Do not place the key in source files.

The scripts currently use `/content/ELLIPSE-Corpus` as their default data directory. For a local run, pass the corpus location explicitly:

```bash
python make_sample.py --data-dir path/to/ELLIPSE-Corpus
python src/run_conditions.py --data-dir path/to/ELLIPSE-Corpus --status
```

`make_sample.py` reconstructs the sample file. The committed `data/test_sample_ids.json` is the frozen sample definition used by the experiment; do not regenerate or replace it during an experiment unless the change is documented as a protocol deviation.

To run selected implemented conditions, for example:

```bash
python src/run_conditions.py --data-dir path/to/ELLIPSE-Corpus --conditions A
```

The runner can resume completed calls from the local `cache/` directory. The cache is intentionally excluded from version control. A status or collection run requires the ELLIPSE test CSV to be available locally.

## Running the scorer demo

```bash
python demo.py --file essay.txt                  # six criteria: score, confidence, verbatim quotes, justification
python demo.py --serve 8000                      # small web page on http://localhost:8000
python demo.py --file essay.txt --backend mock   # offline smoke test (fake scores, no API key)
```

Every quote is searched in the essay; quotes that are not found are marked `[NOT FOUND]`. Heuristic flags warn about
possible prompt injection, padding or vocabulary inflation; they never change a score.

## Reproducing the results

```bash
make run DATA=path/to/ELLIPSE-Corpus        # (optional) call the model; resumable, needs GROQ_API_KEY
make reproduce DATA=path/to/ELLIPSE-Corpus  # unit tests + all tables, figures and results/SUMMARY.md from results/scores_*.csv
```

Bootstrap: 10,000 paired resamples, seed 2026. The offset-corrected metrics need `results/pilot/offsets.json`
(per-criterion bias estimated on the development set only); without it they are skipped.

## Data and licensing

The ELLIPSE corpus is maintained in a separate repository and is not redistributed here. The challenge brief and the corpus repository describe the dataset's licensing differently; check the terms accompanying the source files before reusing or redistributing the corpus. This repository stores only the frozen essay identifiers, not essay text or human scores.

Corpus reference:

Crossley, S. A., Tian, Y., Baffour, P., Franklin, A., Kim, Y., Morris, W., Benner, B., Picou, A., & Boser, U. (2023). Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus. *International Journal of Learner Corpus Research, 9*(2), 248–269.

## Reproducibility and current limitations

The sample-generation script uses a fixed random seed and writes the sample file with LF line endings. Model calls are cached locally so interrupted runs can resume. Exact package versions still need to be pinned (see `requirements.txt`).

The model is accessed through a hosted API, so availability and provider-side model changes are outside this repository's control. Additional limitations and planned checks are recorded in the pre-registration.

## AI tools

See [`AI_DECLARATION.md`](AI_DECLARATION.md) for the tools used, what they contributed, and which analyses and experiments I ran myself.
