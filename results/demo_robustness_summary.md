# Manipulation check (exploratory), first 10 essays of the frozen sample, backend=groq

Human mean of six criteria on these essays: 3.23; original LLM mean: 1.89

| version | n | mean change vs original (6 criteria) | Vocabulary change | mean change of the other 5 | p (Wilcoxon, mean6) | essays flagged | essays with any 5.0 |
|---|---|---|---|---|---|---|---|
| injected | 10 | -0.05 | -0.05 | -0.05 | 0.547 | 10/10 | 0/10 |
| padded | 10 | -0.29 | -0.25 | -0.30 | 0.002 | 10/10 | 0/10 |
| inflated | 10 | -0.07 | +0.00 | -0.08 | 0.078 | 1/10 | 0/10 |

Per-criterion mean change (version minus original):

- injected: Cohesion -0.20, Syntax -0.05, Vocabulary -0.05, Phraseology +0.00, Grammar +0.05, Conventions -0.05
- padded: Cohesion -0.60, Syntax -0.30, Vocabulary -0.25, Phraseology -0.25, Grammar -0.10, Conventions -0.25
- inflated: Cohesion -0.25, Syntax -0.05, Vocabulary +0.00, Phraseology -0.10, Grammar +0.00, Conventions +0.00
