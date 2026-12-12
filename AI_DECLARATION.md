# Declaration of AI Tools

*Final version, submitted with the repository, technical report and slides.*

## Tools

- **Claude (Anthropic)**, chat interface (claude.ai), used in more than one conversation (two accounts/sessions) as a research, coding and writing assistant. The model identified in the conversations was Claude Sonnet 5.5; the model can change within a conversation. Claude used web search in some conversations to find and check literature.
- **Qwen3.8-27B via Groq** (`qwen/qwen3.8-27b`): the model evaluated in the study. It was **not** used as a coding or writing assistant.

No other AI assistant (no Copilot, ChatGPT, Gemini, etc.) was used.

## What I did myself

- I chose the research setup and the question (research question 2), the free Groq API, local and Colab execution, and the repository structure, given the time and the limits of the free tier.
- I read the three main papers (Lai, Wolfe & Vickers, 2015; Bannò, Knill & Gales, 2026; Kucia et al., 2026) and the pre-registration.
- I reproduced the human-halo and within/cross-rater computations in Colab and checked that they matched the reference calculations.
- I ran the development pilot, generated and froze the evaluation sample, and **made all API calls** for conditions A, B, C, R and the evidence mode (EV). Claude never called the Groq API or ran any experiment.
- I applied the model-selection rule on the development set. The first per-essay dev file was not saved, so the Qwen figure (0.56) and the bias offsets come from a repeat of the dev run (0.563 in the first run); this is disclosed in the report.
- I adapted scripts to my environment (paths, model configuration, arguments), ran the analysis, the unit tests and the demo on my machine, and reported problems that I found while running things: a sample-file SHA-256 mismatch caused by Windows line endings, and the runner continuing to wait after daily API-limit errors. The code was then changed to fix them.
- I decided how to disclose the timing of the pre-registration tag (it was created after condition A had been run and B had started) and wrote this into the protocol rather than presenting it as earlier.
- I reviewed the first-pass AI ratings of the 30 quote-support pairs and changed 7 of them; the final ratings are in `results/tables/quote_manual_check.csv`.
- I edited the text of the technical report (for example the model-selection paragraph) and I submit it as mine.

## How Claude helped

**Research planning**
- Compared the five research questions and helped shape the selected one (criterion-level scoring and the halo effect).
- Helped draft the design, hypotheses, token budget and schedule; explained pre-registration, QWK, correlation, bias, noise and the correction for attenuation.

**Literature**
- Searched for and summarised papers, and checked bibliographic details of the references in the report. It could not read the ELLIPSE corpus paper directly in the first conversation, so the corpus README and rubric files were used for the corpus description.

**Data checks**
- Computed corpus split sizes, human-halo statistics, within/cross-rater correlations, inter-rater QWK and residual reliability in its own environment, and later recomputed the halo index independently with pandas on my real score files. I reproduced the human-halo and within/cross-rater numbers myself; I have not independently reproduced the residual-reliability calculation.

**Code (drafted by Claude, run by me)**
- First phase: `dev_pilot.py`, `make_sample.py`, `src/prompts.py`, `src/run_conditions.py`, `PREREGISTRATION.md` and other documentation, tested offline with a stub model (no real API calls). It also proposed the model-selection rule.
- Second phase: `make_rubric.py` (builds `rubric/rubric.json` from the official ELLIPSE rubric document), `src/evidence_scorer.py`, `src/mock_backend.py`, `demo.py`, `demo_robustness.py`, `make_demo_essays.py`, `src/analyze.py` (including the later fix for the offsets file format), the unit tests in `tests/`, the `Makefile`, and `DEVIATIONS.md`. These were first tested offline on synthetic scores and a stub model, then run by me on the real cache and data.

**Report, slides and checks**
- Drafted the technical report and the slides, and their build scripts (`report/make_report.py`, `slides/make_slides.py`) and speaker notes, from my real result tables.
- Made the first-pass ratings of the 30 quote-support pairs (reviewed and changed by me, see above).

## Responsibility

I take responsibility for the submitted code, numbers, report and slides, and I can explain them. Using AI assistance does not replace that responsibility. Results come from my own runs of the code on the ELLIPSE data; where Claude computed something in its own environment, it was a cross-check, not a source of the reported results.
