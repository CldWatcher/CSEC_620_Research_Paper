PY ?= python

.PHONY: reproduce tables check data e1 e2 e3 e4

# Regenerate every result, table and figure from the committed frozen thresholds (see reproduce.py)
reproduce:
	$(PY) reproduce.py

# Only metrics.json and paper/*.tex from the committed result files (seconds)
tables:
	$(PY) reproduce.py tables

check data e1 e2 e3 e4:
	$(PY) reproduce.py $@
