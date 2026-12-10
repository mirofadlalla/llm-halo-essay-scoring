# One command regenerates every table/figure from the committed score files:
#   make reproduce DATA=path/to/ELLIPSE-Corpus
# Calling the model again (needs GROQ_API_KEY and free-tier quota, resumes from cache/):
#   make run DATA=path/to/ELLIPSE-Corpus
DATA ?= /content/ELLIPSE-Corpus
PY ?= python

reproduce: test analyze

test:
	$(PY) -m unittest discover -s tests -v

analyze:
	$(PY) src/analyze.py --data-dir $(DATA)

collect:
	$(PY) src/run_conditions.py --data-dir $(DATA) --collect
	$(PY) src/evidence_scorer.py --data-dir $(DATA) --collect

run:
	$(PY) src/run_conditions.py --data-dir $(DATA)
	$(PY) src/evidence_scorer.py --data-dir $(DATA)
	$(MAKE) collect analyze DATA=$(DATA)

rubric:
	$(PY) make_rubric.py

.PHONY: reproduce test analyze collect run rubric
