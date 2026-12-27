PY := .venv/bin/python

.PHONY: all setup data run eval open-judge report paper site app test clean-results

all: data run eval report

setup:
	uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

data:            ## build splits (BioASQ must already be in data/, see scripts/get_data.md)
	$(PY) -m src.data_load

run:             ## generate answers (cached in outputs/; resumes if interrupted)
	PY=$(PY) sh scripts/run_all.sh

eval:            ## score cached outputs -> results/
	PY=$(PY) sh scripts/eval_all.sh && PY=$(PY) sh scripts/final_eval.sh

open-judge:      ## optional: train the distilled open judge (needs ~8 GB free GPU memory), then back-test it
	PY=$(PY) sh scripts/open_judge_data.sh && $(PY) -m src.open_judge train && $(PY) -m src.open_judge backtest

report:          ## tables + figures from results/
	$(PY) -m src.robustness > /dev/null && $(PY) -m src.costs && $(PY) -m src.report_table && $(PY) -m src.figures && $(PY) scripts/build_docs.py && $(PY) scripts/build_site.py

paper:           ## paper draft PDF from results/ (needs pdflatex)
	$(PY) scripts/build_paper.py

site:            ## results explorer data (site/data.json) from results/
	$(PY) scripts/build_site.py

app: site        ## live check + explorer at http://127.0.0.1:8790 (needs Ollama and a signed-in Claude Code CLI)
	$(PY) -m app.server

test:
	$(PY) -m pytest -q tests
