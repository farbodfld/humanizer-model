# Progress

## Status (2026-12-28)

| Phase | State |
|---|---|
| 0 Setup | Folder, git and Kaggle CLI ready. Open: Kaggle account, phone verification, login, GPU check |
| 1 Human texts | Notebook written and tested on the laptop. Open: run on Kaggle, read 30 texts by hand |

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

## Known gaps

- Not yet run on Kaggle itself.
- Texts over 260 words are few, mainly in academic and email.
- The date of RAID wiki rows is not confirmed.

## Next step

1. Kaggle account, phone verification, `kaggle auth login`.
2. Push the private notebook, download the output to `data/pilot/`, read 30 texts by hand.
3. Test each of the four AI-side models on 20 texts: does it fit on one T4, speed, quota use, output quality.
