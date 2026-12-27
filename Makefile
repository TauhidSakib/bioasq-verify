PY := .venv/bin/python

.PHONY: all setup data run eval report test clean-results

all: data run eval report

setup:
	uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

data:            ## build splits (BioASQ must already be in data/, see scripts/get_data.md)
	$(PY) -m src.data_load

run:             ## generate answers (cached in outputs/; resumes if interrupted)
	PY=$(PY) sh scripts/run_all.sh

eval:            ## score cached outputs -> results/
	PY=$(PY) sh scripts/eval_all.sh && PY=$(PY) sh scripts/final_eval.sh

report:          ## tables + figures from results/
	$(PY) -m src.costs && $(PY) -m src.report_table && $(PY) -m src.figures && $(PY) scripts/build_docs.py

test:
	$(PY) -m pytest -q tests
