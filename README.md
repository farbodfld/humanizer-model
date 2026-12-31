# Humanizer model

An English text rewriting model: AI-style text in, natural human-style text out, with facts, numbers and names unchanged.

## Approach

1. Collect real human text written before 30 Nov 2022 (the training target).
2. Let several open-weight LLMs rewrite it in a typical AI style (the training input).
3. Fine-tune Qwen3-8B-Base with QLoRA in the reverse direction.
4. Evaluate fact preservation, naturalness and detector scores against the real human text.

A 1,200-pair pilot comes first. It is scaled to about 20,000 pairs only if the pilot works.

## Layout

| Path | Content |
|---|---|
| `kaggle/01_pilot_human_texts/` | Collects 1,200 human texts, 200 for each of 6 styles. CPU only |
| `kaggle/00_gpu_check/` | Checks that the GPU is visible |
| `kaggle/02_model_test/` | Compares four open models on 20 texts: memory, speed, facts kept |
| `kaggle/03_build_pairs/` | Rewrites the 1,200 texts with four models, filters the pairs, retries rejected ones once |
| `kaggle/04_train_pilot/` | Splits the pairs and trains Qwen3 base models with QLoRA (test run) |
| `kaggle/05_train_8b/` | Trains Qwen3-8B-Base on the pilot pairs, keeps the best adapter, writes validation outputs |
| `kaggle/06_evaluate/` | Writes outputs for the test texts and scores them with two AI-text detectors |
| `kaggle/07_scratch_control/` | Control test: LLM texts written from scratch, humanized and scored with the same detectors |
| `kaggle/08_fact_input/` | Test of a new training input: the LLM writes from a list of facts instead of rewriting the text |
| `kaggle/09_three_rounds/` | Runs the LLM texts through the adapter three times and measures detectors and facts after each round |
| `kaggle/10_own_texts/` | Compares the model with an online humanizer on private test texts (the texts are not in this repo) |
| `kaggle/11_copy_test/` | Statements and proposals about invented people: how much does the model rewrite, with other style tags and shorter parts |
| `kaggle/12_formal_human_texts/` | Collects 3,710 formal human texts: proposals, essays, business email. CPU only |
| `kaggle/13_build_formal_pairs/` | Rewrites the formal texts with four models, filters the pairs and checks the meaning of the humanizer pairs |
| `kaggle/14_train_formal/` | Trains Qwen3-8B-Base with and without the humanizer pairs, one run on each card, and writes candidates for held-out texts |
| `scripts/check_outputs.py` | Counts changed numbers, names and quotes in the model outputs |
| `scripts/detector_report.py` | Compares detector scores of AI input, model output and human text |
| `scripts/fact_input_report.py` | Compares the fact-list input with the old rewrite: facts and detector scores |
| `scripts/rounds_report.py` | Detector scores, similarity and fact checks after each rewriting round |
| `scripts/make_training_set.py` | Joins all pairs into one training set, splits it by document and stops if a held-out or private text is in the training part |
| `scripts/select_humanizer_pairs.py` | Selects the best commercial humanizer outputs as training pairs and splits them by topic |
| `scripts/make_blind_test.py` | Makes a page for blind reading |
| `scripts/build_notebook.py` | Builds the `.ipynb` from the `# %%` Python source |
| `DATA_SOURCES.md` | Source, columns and licence of every dataset and model |
| `PROGRESS.md` | Status, results, decisions, next step |

`data/` stays local and is never committed.

## Setup (Windows PowerShell, Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\kaggle.exe auth login
```

Edit the `.py` file, not the `.ipynb`, then rebuild:

```powershell
python scripts/build_notebook.py kaggle/01_pilot_human_texts/pilot_human_texts.py
```

Put your Kaggle username in `kernel-metadata.json`, check that `is_private` is `true`, then:

```powershell
.\.venv\Scripts\kaggle.exe kernels push -p kaggle/01_pilot_human_texts
```

## Limits

Some sources allow non-commercial research only, see `DATA_SOURCES.md`. No detector result is guaranteed or permanent.
