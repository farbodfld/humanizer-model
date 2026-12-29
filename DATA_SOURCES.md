# Data sources

Checked on 2026-12-28 on each source's own page. Columns and labels were confirmed by printing real rows.

## Human text (pilot)

| Style | Source | Columns used | Licence or terms | Age of text |
|---|---|---|---|---|
| web | [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), 5 crawls 2013-2021 | `text`, `id`, `url`, `date`, `language_score` | ODC-By; Common Crawl terms also apply | crawl date checked per row, up to 2021 |
| email | [EnronSent v1.0](https://wstyler.ucsd.edu/enronsent/) | 45 plain text files, no columns | Public domain. The author asks users to respect the privacy of the people in it | before 2004 |
| blog | [Blog Authorship Corpus](https://u.cs.biu.ac.il/~koppel/BlogCorpus.htm), read through the copy [tasksource/blog_authorship_corpus](https://huggingface.co/datasets/tasksource/blog_authorship_corpus) | `id` (author), `age`, `date`, `text` | **Non-commercial research only** (original page). The copy is tagged Apache-2.0; we follow the original | 2004 or earlier, year checked per row |
| opinion | [yaful/MAGE](https://huggingface.co/datasets/yaful/MAGE) | `text`, `label`, `src` | Apache-2.0 on Hugging Face; the GitHub README badge says CC BY 4.0. Original texts have their own terms | collection published in 2023; no date per row |
| academic | [gfissore/arxiv-abstracts-2021](https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021) | `id`, `abstract`, `categories` | CC0 1.0 | up to 2021, taken from the arXiv id |
| news | [liamdugan/raid](https://huggingface.co/datasets/liamdugan/raid) | `model`, `attack`, `domain`, `source_id`, `generation` | MIT for the collection. Original texts have their own terms | BBC news (corpus from 2006), book summaries (corpus from 2013), Wikipedia introductions; no date per row |

Notes:

- **MAGE label: 1 = human, 0 = machine.** Confirmed on all 56,819 rows of `test`: every label 1 row has a `*_human` source.
- MAGE human sources used: `cmv_human` 80, `eli5_human` 60, `wp_human` 60. `yelp_human` is left out so it can serve as unseen text in the final test.
- MAGE text has small artefacts from its own cleaning, for example "/" removed between words ("blamejustified").
- RAID clean human rows are `model == "human"` and `attack == "none"`. Human rows also exist with attacks and must be skipped.
- RAID `train.csv` is 11.8 GB, sorted by domain. The notebook finds the human rows with range requests.
- RAID wiki rows come from GPT-wiki-intro (published 2023). A date before Nov 2022 is likely but **not confirmed**.
- Blog authors aged under 18 are excluded. One post per author.
- Emails: people, phones, email addresses and street addresses are replaced automatically. Some surnames can remain, so the output stays private.
- BAWE is not used in the pilot (needs registration, non-commercial).

**If the model is ever sold:** drop the blog corpus and review the original terms behind MAGE and RAID.

## Models for the AI side (approved and tested 2026-12-28)

Licences read from each model card. All are open downloads without an access request.

| Model | Size | Licence |
|---|---|---|
| [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | 14.8B | Apache-2.0 |
| [google/gemma-4-12b-it](https://huggingface.co/google/gemma-4-12b-it) | 12.0B | Apache-2.0 |
| [mistralai/Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | 8.9B | Apache-2.0 |
| [microsoft/phi-4](https://huggingface.co/microsoft/phi-4) | 14.7B | MIT |
| Reserve: [ibm-granite/granite-4.1-8b](https://huggingface.co/ibm-granite/granite-4.1-8b) | 8.8B | Apache-2.0 |

Filter only, not used to write text: [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), Apache-2.0.

## Models that are trained

4-bit copies of the official base models, Apache-2.0: [unsloth/Qwen3-8B-Base-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen3-8B-Base-unsloth-bnb-4bit) and, for the pipeline test only, [unsloth/Qwen3-0.6B-Base-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen3-0.6B-Base-unsloth-bnb-4bit).

## Detectors (evaluation only)

| Detector | Code licence | Scoring models |
|---|---|---|
| [Binoculars](https://github.com/ahans30/Binoculars) | BSD-3-Clause | falcon-7b and falcon-7b-instruct (Apache-2.0) |
| [Fast-DetectGPT](https://github.com/baoguangsheng/fast-detect-gpt) | MIT | the same Falcon pair, and gpt-neo-2.7B (MIT) as a second version |

The formulas were rewritten in `kaggle/06_evaluate/` and checked against the published ones.
