# Speaker notes (15 minutes: about 90 seconds per slide)

**1 Title (30 s).** "I asked whether the six criterion scores an LLM gives an essay carry separate information, or are one general impression repeated six times. 300 held-out ELLIPSE essays, one open-weight 27B model, five conditions, pre-registered hypotheses."

**2 Question (90 s).** Why it matters: criterion scores are sold as diagnostic feedback. Halo is an old rater problem (Thorndike; Lai et al. separate true from illusory halo). Gap: single human rater as the reference, joint vs separate calls, and what survives after removing the shared impression. Read the four hypotheses with their directions: H1 LLM halo above a single rater; H2 separate calls lower; H3 weak positive residual agreement; E1 exploratory order effect.

**3 Design (90 s).** Official test split held out (39.7%); frozen stratified sample of 300 because of free-tier quota; 40 dev essays only for model choice and offsets. Five conditions, one factor changes each time. Same model, same parser, temperature 0 (R at 0.7 is the noise control). Baselines and a human rater-vs-rater ceiling.

**4 Provenance (90 s). Say this before they ask.** "The tag came after A had run and B had started, so it does not prove the protocol preceded all the data. A ran on 8 December, B started while A was still running; the first commit is dated 9 December, before any output was inspected; R and C finished on 9 December. What I can show: the sample hash, the frozen prompts, the plan in the protocol, and every later change logged in DEVIATIONS.md. Exploratory work is labelled."

**5 Metrics (60 s).** Halo index = mean pairwise Spearman. Single rater as reference. QWK, MAE, Spearman per criterion. Paired bootstrap 10,000 resamples, Holm, Cohen's q, smallest effect 0.05. Noise control and attenuation correction.

**6 Result 1 (90 s).** H1 +0.207 [0.166, 0.248]: supported. H2 -0.062 [-0.116, -0.014]: reversed, a negative result I report as is. Separate calls did not reduce halo. Explanation (untested): the shared component is the model's overall impression.

**7 Result 2 (120 s).** The key caution: the model is far more reproducible (0.69-0.83 vs 0.46-0.57), and noise lowers correlations. After correction the halo is 0.947 vs 0.971, so I claim "no evidence of extra halo", not "no halo". H3: 0.116 vs human ceiling 0.138; signal in Conventions, Cohesion, Phraseology; nothing detectable for Syntax, Vocabulary, Grammar.

**8 Result 3 (90 s).** Raw QWK 0.14, below a surface-feature baseline (0.29), because scores are 1.3 points low. With offsets from 40 dev essays: QWK 0.52, MAE 0.41, similar to human-human (0.51, conservative). But the bias grows with essay quality and the range is compressed, so one constant offset is not a real fix.

**9 Evidence mode, demo, manipulation (120 s + live demo).** 890/900 quotes verbatim; confidence 0.91 but positively correlated with error, so not calibrated. Manipulation check n=10: no manipulation raised scores; repetition lowered them. A single-essay anecdote did not replicate. Flags are my own regexes, not proof of robustness. Then run the demo.

**10 Failures, limits, next (90 s).** Name the failures first (H2, noise, calibration, confidence, provenance). Next experiment: controlled single-criterion edits on 150 essays, two models, level-dependent calibration.

## Likely questions
- **Is the high halo a bias or just reliability?** Cannot separate with these data; attenuation correction says no difference but is unstable near 1; the criterion-specific part is reproducible (residual test-retest 0.41).
- **Why was H2 reversed?** Not known. Candidate: the single-criterion prompt gives less to differentiate on, or the 80-essay subset. Untested.
- **Why are the scores so low?** Systematic negative bias of about 1.3 points, worst on Grammar; consistent with Kucia et al. on ELLIPSE.
- **Why only 300 essays?** Free-tier token quota; the whole test split was held out and the sample is stratified and frozen.
- **Are offsets leaking?** Learned on 40 train essays, none in the test sample; but estimated with prompt A, so corrected numbers favour A and cross-condition comparisons use raw scores.
- **Contamination?** Possible, untested; ELLIPSE is public.
- **Which parts did AI help with?** See AI_DECLARATION.md; be ready to explain every line of the code and the report.
