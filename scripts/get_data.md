# Getting the data

## BioASQ Task B (required, manual)
BioASQ data cannot be redistributed, so it is not in this repo.

1. Register (free) at http://participants-area.bioasq.org/ . Approval can take 1–2 days.
2. Log in → *Datasets* → download the latest **Task B training set** (e.g. `BioASQ-training13b.zip`).
3. Unzip it and set the path in `config.yaml` (`data.bioasq_path`), e.g.
   `data/bioasq/training13b.json`.

The loader (`src/data_load.py`) reads only from that local path.

## PubMedQA (automatic)
`make data` downloads `qiaojin/PubMedQA` (config `pqa_labeled`, 1,000 expert-labelled
questions) from Hugging Face into `data/pubmedqa/`.
