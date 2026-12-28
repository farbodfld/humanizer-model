# Progress

## Status (2026-12-28)

| Phase | State |
|---|---|
| 0 Setup | Folder, git, Kaggle CLI and login ready. Open: GPU check (pushed, waiting in the Kaggle queue) |
| 1 Human texts | Done on Kaggle: 1,200 texts, identical to the laptop run. 30 texts read by hand, all ok |

## Results

Full local test run of the notebook: 1,200 texts, 200 per style, about 1 minute, no GPU.

| Style | Median words | Under 80 | 80-159 | 160-259 | 260-400 |
|---|---|---|---|---|---|
| web | 115 | 56 | 76 | 39 | 29 |
| email | 95.0 | 71 | 85 | 33 | 11 |
| blog | 107.5 | 66 | 82 | 31 | 21 |
| opinion | 102.5 | 71 | 62 | 49 | 18 |
| academic | 139.5 | 36 | 87 | 70 | 7 |
| news | 173 | 34 | 54 | 84 | 28 |

- No 10-word sequence is shared with the private test set.
- Email anonymisation is not perfect: a scan still showed a small number of real surnames.

## Decisions

- Yelp reviews are kept out of training as the unseen text type.
- Academic uses arXiv only in the pilot. At most 40 abstracts per field.
- Email keeps only blocks with a greeting and a signature, because EnronSent has no message separators.
- At most 35% of emails are shorter than 80 words.

- AI side uses four models: Qwen3-14B, Gemma 4 12B it, Ministral 3 8B Instruct, phi-4. Reserve: Granite 4.1 8B.
- The AI-side models run as 4-bit GGUF files in llama.cpp, two at a time, one per T4.

## Known gaps

- Texts over 260 words are few, mainly in academic and email.
- The date of RAID wiki rows is not confirmed.

## Next step

1. Get the GPU check result.
2. Get the result of the four-model test on 20 texts (`kaggle/02_model_test`, pushed, waiting for a GPU): memory, speed, quota use, facts kept.
3. Build the AI side for all 1,200 texts, add the embedding similarity filter, report the rejection rate.
