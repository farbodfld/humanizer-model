# Progress

## Status (2026-12-29)

| Phase | State |
|---|---|
| 0 Setup | Done. Kaggle gives two T4 cards (14.6 GB each), fp16 works |
| 1 Human texts | Done on Kaggle: 1,200 texts, identical to the laptop run. 30 texts read by hand, all ok |
| 2 AI side and filters | Done: 1,028 pairs, 14.3% of the texts lost. After the final similarity limit: 1,005 pairs |
| 3 Training test | Done: 0.6B full epoch and 8B for 12 steps, loss falls, adapters saved |
| 4 Pilot training 8B | Done: 2 epochs, best adapter saved on Kaggle (private) |
| 5 Evaluation | Facts and detectors measured. Blind reading done: no clear win |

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

### Four-model test (Kaggle, 20 texts per model, 12 minutes, 0.22 h of quota including the GPU check)

| Model | GPU memory | Tokens/s | Hours for 1,200 texts | Median word overlap with the original (prompts a, b) | Passed the checks |
|---|---|---|---|---|---|
| Qwen3-14B | 10.1 GB | 20.5 | 3.3 | 0.97 | 3 of 20 |
| Gemma 4 12B it | 8.9 GB | 28.0 | 2.5 | 0.70 | 12 of 20 |
| phi-4 | 10.6 GB | 18.5 | 3.5 | 0.57 | 13 of 20 |
| Ministral 3 8B Instruct | 6.4 GB | 44.1 | 1.6 | 0.36 | 7 of 20 |

- Qwen3-14B almost copies the text with the current prompts. It needs a stronger instruction.
- Ministral adds introductions and markdown, and once invented the full name behind an abbreviation.
- Prompt type c often turns the text into a report about its author ("The author believes ...").
- The checks also reject good rewrites: 900am against 9:00 AM, curly against straight apostrophes, "Thanks" read as a name. The pass counts are therefore too low.
- With the corrected checks the same 80 rewrites give: Gemma 17, phi-4 14, Ministral 13, Qwen 3 of 20.

### Second four-model test (same 20 texts, new prompts and checks, 12 minutes, 0.21 h of quota)

| Model | Tokens/s | Hours for 1,200 texts | Median word overlap (all prompts) | Passed, test 1 rechecked | Passed, test 2 |
|---|---|---|---|---|---|
| Qwen3-14B | 20.5 | 3.3 | 0.63 | 3 of 20 | 18 of 20 |
| Gemma 4 12B it | 27.9 | 2.5 | 0.49 | 17 of 20 | 19 of 20 |
| phi-4 | 23.6 | 2.7 | 0.54 | 14 of 20 | 16 of 20 |
| Ministral 3 8B Instruct | 59.4 | 1.2 | 0.28 | 13 of 20 | 11 of 20 |

- Qwen3-14B no longer copies the text.
- Ministral still changes direct quotes, drops names, and once invented numbers. The checks caught these.
- Prompt type c is weak (12 rewrites only): Qwen and Gemma nearly copy (overlap about 0.85), phi-4 and Ministral turned an email into a template with "[Your Name]".
- The checks miss changes of meaning. Example: phi-4 turned "my mountain" into "the mountain that is my namesake" and passed. About half of the texts were read by hand, not all.
- 20 texts per model is a small sample, so the pass counts are rough.

### AI side of the pilot (Kaggle, 74 minutes, 1.2 h of quota)

1,200 texts gave 1,028 pairs. 172 texts (14.3%) were rejected twice and are lost. First-try rejection was 33.2% (399 of 1,200).

| Model | First-try rejection | Accepted pairs (with retries) | Median word overlap |
|---|---|---|---|
| Gemma 4 12B it | 19.0% | 369 | 0.40 |
| Qwen3-14B | 26.0% | 323 | 0.58 |
| phi-4 | 33.0% | 201 | 0.49 |
| Ministral 3 8B Instruct | 55.0% | 135 | 0.31 |

- Accepted pairs per style: academic 199, email 188, web 171, opinion 161, blog 157, news 152.
- Main reasons on the first try: numbers 136, name lost 128, name added 90, quotes 82, low similarity 70.
- Read by hand: the 50 lowest-similarity rewrites (all already rejected) and 58 accepted pairs.
- Accepted pairs just above the 0.75 limit: 5 of 20 change the meaning, 4 of them from Ministral (of its 8). Random pairs above 0.82: 1 of 20 has a clear error.
- Ministral between 0.82 and 0.95: 18 read, small additions but no reversed meaning.
- Final limit: 0.82 for Ministral, 0.75 for the others. That leaves 1,005 pairs.
- The checks also reject some good rewrites: 8/15/00 against August 15, 2000, "530" against 5:30, "US" against "United States". Fix before scaling up.
- A few human texts are weak targets: spun or spam web text, and song lyrics in blogs. Filter these before scaling up.

### Training test (Kaggle, one T4, 12 minutes, 0.21 h of quota)

| Model | Steps | Validation loss before / after | Validation texts | Seconds per step | Peak memory | Adapter |
|---|---|---|---|---|---|---|
| Qwen3-0.6B-Base | 51 (one epoch) | 1.44 / 1.26 | 100 | 2.1 | 5.9 GB | 177 MB |
| Qwen3-8B-Base | 12 (trial) | 1.14 / 1.05 | 30 | 21.7 | 11.6 GB | 714 MB |

- One full epoch of the 8B model is 51 steps, about 18 minutes.
- The 8B model generates 17 tokens/s, one text at a time.
- Six validation outputs per model were read. After 12 steps the 8B model already rewrites, but it swapped one name in an email, dropped the greeting and the signature, and added extra text after the rewrite in 2 of 6 outputs.
- The 0.6B model changes facts and invents text. It was only used to test the pipeline.

### Pilot training of Qwen3-8B-Base (Kaggle, one T4, 62 minutes, 1.0 h of quota)

- 801 pairs, 2 epochs, 102 steps, 42 minutes of setup and training, peak memory 11.8 GB.
- Validation loss: 1.131 before, 0.982 after epoch 1, 0.977 after epoch 2. It never rose, but the second epoch added little. The best adapter is the last step.
- The saved adapter was loaded again and wrote 3 candidates for each of the 102 validation texts (temperature 1.0, top-p 0.95).

| Check against the AI input, 102 validation texts | First candidate |
|---|---|
| Numbers unchanged | 96.1% |
| Names unchanged | 95.1% |
| Changed quotes | 6 |
| Nearly the same as the input | 4 |
| Extra text or no end | 1 |
| Passes all checks | 85 of 102 (93 of 102 with the best of 3 candidates) |

- Weakest styles: opinion 11 of 16, web 12 of 17, news 11 of 15. Academic 20 of 20, email 18 of 19, blog 13 of 15.
- Average word length: AI input 5.47, model 4.92, human 4.92. This shows a simpler style, it is not a detector result.
- Read by hand: 24 outputs that passed the checks, and the 8 with number, name, length or extra-text flags. 2 of the 24 still had a clear meaning error the checks cannot see. Of the 8 flagged, 3 had serious errors (one invented most of the text), the others were small or harmless.
- Not tested yet: detectors, the test part, and blind reading.

### Evaluation on the 102 test texts (Kaggle, 27 minutes, 0.45 h of quota)

| Check | Target | Result |
|---|---|---|
| Numbers unchanged, first candidate | 95% | 88.2% (12 flagged. About 4 are real errors, the rest are harmless changes such as "4th grade" for "fourth grade") |
| Names unchanged, first candidate | 95% | 93.1% |
| At least one of 3 candidates passes all checks | - | 94 of 102. For the other 8 the app would return the input |
| Clear fact or meaning errors, 60 chosen outputs read | - | 10 of 60, 4 of them in news |
| Invented information among them | at most 3 of 60 | 4 of 60 |
| Blind reading, 30 pairs | clearly better than the AI input | not met: 11 wins, 7 losses, 2 equal |
| Detectors | more human than the AI input | not reached, see below |

The reading was done by one reader only. The 60 outputs had already passed the automatic checks.

Detectors, AUROC against the real human texts (0.5 = cannot tell apart, 1.0 = always finds the AI text):

| Detector | AI input | Model output (chosen) |
|---|---|---|
| Binoculars (Falcon 7B pair) | 0.54 | 0.62 |
| Fast-DetectGPT (Falcon 7B pair) | 0.54 | 0.62 |
| Fast-DetectGPT (GPT-Neo 2.7B) | 0.44 | 0.57 |

- These detectors cannot separate our AI input from human text. So they cannot show an improvement.
- The model output looks slightly more like AI to them than the input. The difference is small but consistent.
- Likely reason, not proven: our AI input is a rewrite of a human text, not a text that an LLM wrote on its own. Real users will bring the second kind.
- The human scores fit the published values (Fast-DetectGPT human mean -0.07, our median 0.11), so the setup looks right, but there is no positive control yet.
- One Falcon model ran in 8 bit because of memory, the published limits were made with bfloat16.

### Control test: 90 texts written from scratch by the four models (Kaggle, 37 minutes, 0.63 h of quota)

Each text was written from a one-sentence brief, then humanized with the same adapter. AUROC against human text (0.5 = cannot tell apart):

| Detector | LLM text | Model output (chosen) | 95% interval of the drop |
|---|---|---|---|
| Binoculars (Falcon 7B pair) | 0.87 | 0.78 | 0.04 to 0.13 |
| Fast-DetectGPT (Falcon 7B pair) | 0.88 | 0.80 | 0.04 to 0.11 |
| Fast-DetectGPT (GPT-Neo 2.7B) | 0.77 | 0.76 | -0.03 to 0.05, no clear change |

- The detectors work: they find real LLM text, but they did not find our pilot input. So the pilot input is not like the text users will bring.
- The model helps a little on real LLM text. At the published Binoculars limit 71% of the LLM texts are flagged, 48% of the outputs, 9% of the human texts.
- Binoculars and Fast-DetectGPT with Falcon use the same models, so they count as one view. The second view (GPT-Neo) shows no clear gain.
- Facts, first candidate: numbers unchanged 95.6%, names unchanged 84.4%. 86 of 90 texts have at least one candidate that passes all checks. Meaning was not read systematically here, only 6 samples.
- In these samples the model mostly swaps words and keeps the sentence structure of the LLM text.

### New input type, written from a fact list: rejected (Kaggle, 31 minutes, 0.52 h of quota)

60 training texts, 2 versions each. A model listed all facts of the human text, then wrote its own text from the list only.

| Check | Old rewrite | New input |
|---|---|---|
| Binoculars, AUROC against human | 0.52 | 0.53 |
| Fast-DetectGPT Falcon | 0.51 | 0.54 |
| Fast-DetectGPT GPT-Neo | 0.44 | 0.44 |
| Versions that pass the automatic checks | not comparable, old pairs were already filtered | 71 of 120 |

- The new input does not look more like LLM text to the detectors than the old one. Texts written from a one-sentence brief scored 0.77 to 0.88.
- Fault in the prompt: 44 of 120 versions repeat the speaker line of the notes ("Nobody, to a writer, in a neutral mood"). The automatic checks did not catch this, so 71 is too high. Only 31 of 60 texts have a version without this fault that passes.
- The fault does not explain the result: the 76 versions without it score 0.50, 0.51 and 0.42.
- 18 versions were read. Many are the notes glued together in short sentences, others invent content.
- Likely reason, not proven: with a complete fact list the model has little freedom, and the content of the human text decides the score. More freedom means other facts, which would teach the humanizer to change facts.

### Three rounds in a row: rejected (Kaggle, 36 minutes)

The 90 LLM texts of the control test, rewritten 3 times with the same adapter. After each round the first candidate that passes the checks against the original is kept.

| Measure | LLM text | Round 1 | Round 2 | Round 3 | Human |
|---|---|---|---|---|---|
| Binoculars, AUROC against human | 0.87 | 0.78 | 0.79 | 0.79 | 0.50 |
| Fast-DetectGPT Falcon | 0.88 | 0.80 | 0.81 | 0.81 | 0.50 |
| Fast-DetectGPT GPT-Neo | 0.77 | 0.76 | 0.76 | 0.77 | 0.50 |
| Flagged at the published Binoculars limit | 71% | 48% | 49% | 51% | 9% |

- All of the gain comes from round 1. Round 1 to round 3 shows no clear change on any detector (every 95% interval includes 0).
- Median similarity to the original: 0.964, 0.949, 0.948. A changed text was found for 86, 88 and 88 of 90.
- 10 texts were read after rounds 1 and 3. Two already had a false claim in round 1. Three got a new meaning error later (a past event became a future one, a wrong claim about standard methods, a garbled sentence). The automatic checks passed all of them.

### Blind reading: no clear win (30 pairs, one reader)

The reader chose the more natural version without knowing the source.

| Model output against | Model chosen | Other chosen | Equal |
|---|---|---|---|
| AI input (20 pairs) | 11 | 7 | 2 |
| Human text (10 pairs) | 2 | 4 | 4 |

- 11 against 7 can be chance (sign test p = 0.48). The target "clearly better" is not met.
- Against the AI input: blog, news, opinion and web 10 wins, 2 losses, 2 equal. Email and academic 1 win, 5 losses. This split was made after seeing the answers and the groups are small, so it is a hint, not a result.
- 6 of 10 times the model output was equal to or better than the human text.
- The AI input here is a rewrite of human text, not a text written from scratch. Naturalness only: facts were not part of the question.

## Decisions

- Yelp reviews are kept out of training as the unseen text type.
- Academic uses arXiv only in the pilot. At most 40 abstracts per field.
- Email keeps only blocks with a greeting and a signature, because EnronSent has no message separators.
- At most 35% of emails are shorter than 80 words.

- AI side uses four models: Qwen3-14B, Gemma 4 12B it, Ministral 3 8B Instruct, phi-4. Reserve: Granite 4.1 8B.
- The AI-side models run as 4-bit GGUF files in llama.cpp, two at a time, one per T4.

- AI side for the 1,200 texts: all four models, prompt types a and b only (changed from the plan, which allowed up to 20% of type c). A rejected text gets one more try with Qwen3-14B or Gemma.
- Split by doc_id inside each style: 801 train, 102 validation, 102 test. No shared documents and no shared 12-word sequence between train and the other parts.
- Training uses Unsloth with the plain transformers Trainer instead of TRL, so the loss mask (human text only) is our own checked code.

## Humanizer outputs as training data (2026-12-30)

- Decision changed: filtered humanizer outputs may be used for training and should be a main part of the data. Before, they were not allowed.
- Selection from HumanizerBench: 125 train and 31 test pairs. No topic is shared between the two. 22 personal statements in train, 6 in test.
- The LLM text and the humanizer output share about 30% of their words in order (median). In our pilot training pairs it is 48%, so these pairs teach stronger rewriting. Median length is about 385 words, in the pilot 120.
- GPTZero rates all of them human (that is the filter). Pangram has a verdict for 80 of the 156 and rates 38 of these human.
- Read by hand: 7 pairs, one per tool, mostly the first part. The automatic filter misses some meaning changes, for example "automation transforms the nature of labor rather than its volume" became "it does not make labor laborious". A stricter meaning check is needed before training.
- 125 pairs are too few to be the main part. Nothing was trained on them yet.

## Formal human texts (2026-12-30)

- 3,710 new human texts: 1,550 proposals, 1,080 essays, 1,080 business emails. Collected on the laptop by streaming, no source file was stored. The Kaggle run of the same code is needed as input for the next notebook.
- Median length: proposals 292 words, essays 236, emails 124.
- No document of the pilot is used again and no 12-word sequence is shared with the private test texts.
- 175 documents share a 12-word sequence with another document, so the split must keep such documents together.
- Samples of every type were read. Problems found and fixed: several emails glued together, spelling and grammar mistakes in essays, very short proposal pieces. A few small mistakes and glued emails remain.
- Most proposal texts are summaries in the third person. Essays are by school students and few topics cover most of them. There is still no human source for personal statements.
- The copy test (kernel 11) was cancelled on Kaggle before it started, so it has no result.

## AI side of the formal texts (kernel 13, started 2026-12-30)

- In the pilot, 21% of the training pairs shared more than 60% of their words in order. This is one likely reason why the model copies. Such pairs are now rejected.
- Half of the texts use a new prompt that asks the model to write its own version. The other half use the two old prompts.
- Different ways to write a date or time no longer count as an error. The meaning of long texts is compared at the beginning and at the end.
- In the same run two models look for meaning changes in the 156 humanizer pairs.
- Estimate: 6 to 8 hours of GPU quota. The copy test is not repeated, the next trained model is measured instead.

- No GPU on Kaggle so far. The first run waited 16 hours in the queue and was cancelled. On 2026-12-31 it was sent again and also started by hand in the browser. The page showed queue position 2082, and the same number 7 hours later. No GPU quota was used.
- Backup: the same notebook now also runs on free Colab with one T4. `scripts/make_colab_folder.py` makes the folder for Google Drive. Results are copied to Drive every two minutes and the next session continues from there.
- Tested on the laptop with a fake model server: Colab mode, a cut-off with an empty disk, a failing Drive copy, and the Kaggle mode as before. Not tested: a real Colab session.
- The first run that gets a GPU is kept, the others are stopped.

## Training with and without humanizer pairs (code ready 2026-12-31, not started)

- `scripts/make_training_set.py` joins pilot, formal and humanizer pairs. Pilot and humanizer splits stay as they are. New: 40 validation and 40 test pairs for each formal style, split by document.
- Pilot training pairs that share more than 60% of their words with the input are left out (165 of 801).
- `kaggle/14_train_formal/` trains two models at the same time, one on each T4: without humanizer pairs, and with them (each used 3 times). The first run repeats long human pairs instead, so both have the same number of steps.
- Both models and the pilot model then write 3 candidates for the same 127 held-out texts. 31 of them were written from scratch by an LLM, which is the real use.
- Personal statements use the style tag of essays, because 22 pairs are too few for a tag of their own.
- Tested on the laptop with mock pairs, the real tokenizer and fake training libraries: planted leaks are caught, the split is the same in every run, one failing run does not stop the other, both time limits work. Not tested: the real training on a GPU, its memory and its speed.
- Estimate: about 4 to 5 hours of GPU quota for everything, stop limit for training 5 hours and for writing 7 hours.

## Known gaps

- Texts over 260 words are few, mainly in academic and email.
- The date of RAID wiki rows is not confirmed.

## Next step

1. Check the new pairs (kernel 13) by hand and set the final limits.
2. Remove humanizer pairs with a changed meaning.
3. Build about 5,000 pairs with human targets, more than half formal (proposals, essays, email). Then train with and without the humanizer pairs and compare. DPO comes after that.
4. Known fixes: remove adult and spam texts, date and time formats in the checks, more news and web pairs.
