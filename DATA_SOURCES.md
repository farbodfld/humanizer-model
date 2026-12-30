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

## Candidates for the next training set (checked 2026-12-29, not used yet)

Previews of real rows and the dataset cards were read. Nothing below is in the training data.

| Source | What it is | Licence or terms | Verdict |
|---|---|---|---|
| [NSF award abstracts](https://huggingface.co/datasets/davidheineman/nsf-awards) | 525,420 research project summaries with start dates, 1960 to 2025 | US agency data, the copy states no licence. Confirm before use | Good for proposals. Keep awards before 30 Nov 2022. Third person, not a full proposal |
| [Open Grants](https://www.ogrants.org/) | About 550 links to full grant proposals with a year | The site only links. Every PDF has its own licence | Best match for proposals, small, licence check per file |
| [PERSUADE 2.0](https://zenodo.org/records/8221504) | More than 25,000 essays by US school students, grades 6 to 12, with a score | CC BY 4.0 | Good for essays. Only high scores, because many essays have language errors |
| [BAWE](https://www.coventry.ac.uk/research/research-directories/current-projects/2015/british-academic-written-english-corpus-bawe/) | About 3,000 university assignments | Free for researchers, needs registration, non-commercial | Good match, only after registration and reading the conditions |
| [EnronSent](https://wstyler.ucsd.edu/enronsent/) | Business email, already in use | Public domain | Take more |
| [ARB](https://huggingface.co/datasets/giper45/ARB-Dataset) | Ready pairs: human news, web and story text with LLM rewrites | Apache-2.0 | Ready to use, but no formal text. The one preview pair read had invented content, so filter it |
| [AitoHumanPair](https://huggingface.co/datasets/brograrnmer/AitoHumanPair) | Student essays with an LLM rewrite | MIT, no card, origin of the essays not stated | Only after the origin is known |
| [HumanizerBench](https://huggingface.co/datasets/HumanizerBench/humanizerbench) | 3,087 rewrites by commercial humanizers with detector verdicts. Run by one of the tools it ranks | CC BY 4.0. The terms of at least two of the tools forbid training on their output | See below |
| [IvyPanda copy](https://huggingface.co/datasets/qwedsacf/ivypanda-essays) | Essays from a paid essay site | No licence | Rejected |

No large, clean and licensed collection of personal statements was found.

Used for the formal human texts (`kaggle/12_formal_human_texts/`, 2026-12-30). Real rows were printed first:

| Source | Taken | Columns used | Licence |
|---|---|---|---|
| RIO journal, full grant proposals found through the Open Grants list | 300 pieces of 37 documents | article XML, body sections | CC BY 4.0, checked in every file |
| NSF award abstracts, 2003 to 2021 | 1,250 | `awd_id`, `awd_min_amd_letter_date`, `dir_abbr`, `awd_abstract_narration` | NSF says most text on its website is not under copyright ([policy](https://www.nsf.gov/policies/reuse.jsp)). It does not name award abstracts |
| PERSUADE 2.0, training file linked in the [official repository](https://github.com/scrosseye/persuade_corpus_2.0) | 1,080 pieces of 586 essays, scores 5 and 6 of 6 | `essay_id_comp`, `full_text`, `holistic_essay_score`, `prompt_name` | CC BY 4.0 |
| EnronSent | 1,080 business messages | text | Public domain. Names, phones and addresses replaced |

Left out: proposals on figshare (the API returned no licence) and PDF files (broken text).

HumanizerBench, 3,075 finished rewrites, our own count: 1,641 (53%) are human for GPTZero (score 0.5 or more). 39% of these change at least one number.
547 are human for GPTZero, keep all numbers and names, have a similar length and a meaning score of 0.85 or more. 451 are left without the two tools whose terms forbid training,
and 78 come from the tool that publishes the benchmark itself. The terms of the other tools were checked on 2026-12-30:

| Tool terms on training with the output | Tools | Used |
|---|---|---|
| Nothing against it in the terms | StealthWriter, HIX, Rephrasy, Humbot, Ryne, UnAIMyText | Yes |
| Not for competing products, but the tool itself publishes these outputs under CC BY 4.0 | WriteHuman | Yes |
| Not for competing products or models | Clever AI Humanizer, Grammarly | No |
| Forbidden | Phrasly, Super Humanizer, StealthGPT, Undetectable | No |
| Terms could not be read | Humanize AI Pro, AI Humanize io, Walter Writes, SupWriter, StealthBypass | Not until read |

Solvely (not in this dataset) keeps the ownership of its outputs, so they are not used for training.

`scripts/select_humanizer_pairs.py` keeps 156 pairs from the allowed tools: 125 train and 31 test, without a shared topic. 145 more pass the same filter but wait for the terms.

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
