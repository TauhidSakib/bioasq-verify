# Getting the data

## BioASQ Task B (required, manual)
BioASQ data cannot be redistributed, so it is not in this repo (`data/` is git-ignored).

1. Register (free) at http://participants-area.bioasq.org/ . Approval can take 1–2 days.
2. Log in → *Datasets* → *Task B* and download two training sets:
   **BioASQ-training15b** (6,006 questions) and **BioASQ-training13b** (5,389 questions).
3. Unzip them so these files exist (paths are set in `config.yaml`, `data:`):
   - `data/bioasq/15b/BioASQ-training15b/training15b.json`
   - `data/bioasq/13b/BioASQ-training13b/training13b.json`

`make data` (`python -m src.data_load`) then builds the splits:
- **test** = the 619 questions in 15b that are not in 13b (a time split: newer questions than any
  dev question),
- **dev** = 200 older questions (50 per type), used for every choice,
- **test_b3** = 200 of the test questions (50 per type), for the context-length runs.

Only question IDs are written (`splits/*.txt`), never question text or snippets.

## PubMedQA (automatic)
`make data` downloads `qiaojin/PubMedQA` (config `pqa_labeled`) from Hugging Face.
500 of its expert-labelled questions are used as a second test set.
