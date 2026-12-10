# Declaration of AI Tools

*Status at the first commit: 2026-12-09. I will update this document as the project progresses and include the final version with the submission.*

## Tools

- **Claude (Anthropic)** — I used the Claude chat interface as a research and coding assistant. Sonnet 5.5 was the model identified at the time of writing, although the model could be changed during a conversation.
- **Qwen3.8-27B via Groq** — This is the model evaluated in the study. It was not used as a coding assistant.

## My work

I made the main project and execution decisions and carried out the experiments.

- I chose the research setup: Groq's free API, local execution and Google Colab, and the repository structure. These choices were based on the available time and the limits of the free API tier.
- I read the three main research papers (Lai, Wolfe & Vickers, 2015; Bannò, Knill & Gales, 2026; Kucia et al., 2026) and the pre-registration.
- I reproduced the human-halo and within/cross-rater computations in Colab and checked that they matched the reference calculations.
- I ran the development pilot, generated and froze the evaluation sample, and made the API calls for the initial experimental condition.
- I applied the model-selection rule to the development pilot.
- I adapted the pilot script for Colab, including its paths, model configuration, and notebook arguments, and set up the repository.
- During execution, I identified two issues: a sample-file SHA-256 mismatch related to Windows line endings, and the runner continuing to wait after daily API-limit errors. I reported these issues, and the code was subsequently updated to address them.
- I documented the timing of the pre-registration tag in the protocol rather than presenting it as having been committed before the first API run.

## How I used Claude

Claude supported several parts of the work:

**Research planning**
- It helped compare the five research questions and develop the selected question around criterion-level scoring and the halo effect.
- It helped draft the experimental design, hypotheses, token budget, and schedule.
- It explained methodological concepts, including pre-registration, QWK, correlation, bias, and noise.

**Literature**
- It searched for relevant papers and summarised them.
- It could not access the ELLIPSE corpus paper directly, so the corpus README and rubric files were used as additional sources for the corpus description.

**Data checks**
- It calculated corpus split sizes, human-halo statistics, within/cross-rater correlations, inter-rater QWK, and the reliability of criterion-specific residuals in its own environment.
- I independently reproduced the human-halo and within/cross-rater computations. I have not yet independently reproduced the residual-reliability calculation.

**Code and documentation**
- Claude drafted initial versions of `dev_pilot.py`, `make_sample.py`, `src/prompts.py`, `src/run_conditions.py`, `PREREGISTRATION.md`, and other repository documentation.
- It tested code offline using a stub model; those tests did not make real API calls.
- It suggested code changes in response to issues I reported during my own runs.
- It also proposed the model-selection rule used for the development pilot.

I reviewed the code, adapted parts of it for my environment, ran the experiments, and reported execution issues. I am responsible for understanding and being able to explain the submitted implementation; the use of AI assistance does not replace that responsibility.

## Added on 2026-12-09 (after the first commit)

Claude drafted `make_rubric.py`, `src/evidence_scorer.py`, `demo.py`, `src/analyze.py`, `src/mock_backend.py`, the tests,
the `Makefile` and `DEVIATIONS.md`. These were tested offline on synthetic scores and a stub model only; no real model
output has been analysed with them yet. I still need to read and be able to explain every line of these files, run them
on the real cache, and check the quote-support judgements by hand.

## Remaining work

The analysis, evidence-oriented scorer, live demo, technical report, and slides are not complete at this stage. I will update this section as the work progresses and add a final confirmation before submission.
