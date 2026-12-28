# %% [markdown]
# # Phase 3: split the pairs and test the training on one T4
#
# 1. Apply the final similarity limits and split by document: 80% train, 10% validation, 10% test.
# 2. Train Qwen3-0.6B-Base for one epoch. This proves that the whole path works.
# 3. Train Qwen3-8B-Base for a few steps. This measures time and memory before the real pilot training.
#
# Input: the output of the pair notebook. Keep this notebook PRIVATE.

# %%
import collections, gc, glob, json, os, random, re, subprocess, sys, time

T0 = time.time()
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # training uses one card
os.environ["WANDB_DISABLED"] = "true"
KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else os.environ["OUT_DIR"]
SEED = 20221130

LIMITS = {"Ministral-3-8B-Instruct": 0.82}  # chosen by reading 108 rewrites
DEFAULT_LIMIT = 0.75
MAX_LENGTH = 2048
DROP_STYLE_TAG = 0.2
LORA = dict(r=64, lora_alpha=64, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=SEED,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
RUNS = [  # the 4-bit copies of the official Qwen base models, revision fixed. steps None means one full epoch
    dict(name="0.6B", repo="unsloth/Qwen3-0.6B-Base-unsloth-bnb-4bit", revision="850c0130bb116918b142c933f1d3ed158b46b303",
         steps=None, batch=4, accumulate=4, n_validation=100),
    dict(name="8B", repo="unsloth/Qwen3-8B-Base-unsloth-bnb-4bit", revision="c49b94d0d5bc1c0404c71b2174560e24bd5a1e44",
         steps=12, batch=2, accumulate=8, n_validation=30),
]

# %% [markdown]
# ## Split
#
# Rows of one document always stay in the same part. Every style is split separately, so all parts have all styles.

# %%
def load_pairs():
    path = glob.glob("/kaggle/input/**/pilot_pairs.jsonl", recursive=True) or [os.environ["PAIRS"]]
    rows = [json.loads(x) for x in open(path[0], encoding="utf8")]
    return [r for r in rows if r["similarity"] >= LIMITS.get(r["generator"], DEFAULT_LIMIT)]


def split_pairs(rows):
    docs = collections.defaultdict(list)
    for r in rows:
        docs[r["doc_id"]].append(r)
    by_style = collections.defaultdict(list)
    for doc in sorted(docs):
        by_style[docs[doc][0]["style"]].append(doc)
    rng, parts = random.Random(SEED), dict(train=[], validation=[], test=[])
    for style in sorted(by_style):
        ids = by_style[style]
        rng.shuffle(ids)
        n = round(len(ids) * 0.1)
        for part, chosen in (("test", ids[:n]), ("validation", ids[n:2 * n]), ("train", ids[2 * n:])):
            parts[part] += [r for d in chosen for r in docs[d]]
    for part in parts.values():
        rng.shuffle(part)
    return parts


def save_split(parts):
    report = {}
    for name, rows in parts.items():
        with open(f"{OUT}/{name}.jsonl", "w", encoding="utf8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        report[name] = dict(pairs=len(rows), styles=dict(collections.Counter(r["style"] for r in rows)),
                            generators=dict(collections.Counter(r["generator"] for r in rows)))
    return report


# %% [markdown]
# ## Training examples
#
# Plain text, no chat template. The loss counts only the human text and the end token, not the source.

# %%
def prompt_of(row, with_tag=True):
    return (f"[{row['style']}]\n" if with_tag else "") + f"### Source:\n{row['ai_text'].strip()}\n### Rewrite:\n"


def encode(rows, tokenizer, drop_tags):
    rng, out = random.Random(SEED), []
    for r in rows:
        tag = not (drop_tags and rng.random() < DROP_STYLE_TAG)
        source = tokenizer(prompt_of(r, tag), add_special_tokens=False)["input_ids"]
        target = tokenizer(r["human_text"].strip(), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        out.append(dict(input_ids=source + target, labels=[-100] * len(source) + target))
    too_long = sum(len(x["input_ids"]) > MAX_LENGTH for x in out)
    assert not too_long, f"{too_long} examples are longer than {MAX_LENGTH} tokens"
    return out


# %% [markdown]
# ## Install

# %%
def install():
    """Keep the torch build of Kaggle, everything else must fit to it."""
    import importlib.metadata as md
    with open("/tmp/constraints.txt", "w") as f:
        for p in ("torch", "torchvision"):
            f.write(f"{p}=={md.version(p)}\n")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/constraints.txt", "unsloth==2026.12.17",
                    "transformers==4.57.6"], check=True)
    code = ("import importlib.metadata as m\n"
            "for p in 'torch unsloth transformers trl peft bitsandbytes accelerate'.split(): print(p, m.version(p))")
    print(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout, flush=True)


# %% [markdown]
# ## Train and measure

# %%
def train(run, parts):
    from unsloth import FastLanguageModel  # must be imported before transformers
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments

    t = time.time()
    model, tokenizer = FastLanguageModel.from_pretrained(run["repo"], revision=run["revision"], max_seq_length=MAX_LENGTH,
                                                         load_in_4bit=True, dtype=torch.float16)
    model = FastLanguageModel.get_peft_model(model, **LORA)
    info = dict(model=run["name"], load_s=round(time.time() - t), eos=tokenizer.eos_token)
    assert tokenizer.eos_token_id is not None and tokenizer.pad_token_id not in (None, tokenizer.eos_token_id)

    data = encode(parts["train"], tokenizer, True)
    valid = encode(parts["validation"][:run["n_validation"]], tokenizer, False)
    lengths = sorted(len(x["input_ids"]) for x in data)
    info["tokens"] = dict(median=lengths[len(lengths) // 2], longest=lengths[-1], train_total=sum(lengths))
    # check the mask on one example: the part with loss must be exactly the human text and the end token
    x = data[0]
    assert tokenizer.decode([i for i in x["labels"] if i != -100]) == parts["train"][0]["human_text"].strip() + tokenizer.eos_token

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        def pad(key, value):
            return torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch])
        ids = pad("input_ids", tokenizer.pad_token_id)
        mask = torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])
        return dict(input_ids=ids, attention_mask=mask, labels=pad("labels", -100))

    marks = []

    class Clock(TrainerCallback):
        def on_step_end(self, *args, **kwargs):
            torch.cuda.synchronize()
            marks.append(time.time())

    folder = f"{OUT}/adapter_{run['name']}"
    args = TrainingArguments(
        output_dir=f"/tmp/run_{run['name']}", per_device_train_batch_size=run["batch"], per_device_eval_batch_size=2,
        gradient_accumulation_steps=run["accumulate"], num_train_epochs=1, max_steps=run["steps"] or -1, learning_rate=5e-5,
        lr_scheduler_type="cosine", warmup_steps=2, weight_decay=0.01, optim="adamw_8bit", fp16=True, logging_steps=2,
        save_strategy="no", eval_strategy="no", report_to="none", seed=SEED, remove_unused_columns=False,
        prediction_loss_only=True, label_names=["labels"])
    trainer = Trainer(model=model, args=args, train_dataset=data, eval_dataset=valid, data_collator=collate, callbacks=[Clock()])
    torch.cuda.reset_peak_memory_stats()
    info["validation_loss_before"] = round(trainer.evaluate()["eval_loss"], 4)
    t = time.time()
    trainer.train()
    info["train_s"] = round(time.time() - t)
    info["steps"] = len(marks)
    per_step = sorted(b - a for a, b in zip(marks, marks[1:]))
    info["s_per_step"] = round(sum(per_step) / len(per_step), 1)
    full = -(-len(data) // (run["batch"] * run["accumulate"]))
    info["full_epoch"] = dict(steps=full, minutes=round(full * info["s_per_step"] / 60, 1))
    info["train_loss"] = [round(x["loss"], 3) for x in trainer.state.log_history if "loss" in x]
    t = time.time()
    info["validation_loss_after"] = round(trainer.evaluate()["eval_loss"], 4)
    info["s_per_validation_text"] = round((time.time() - t) / len(valid), 2)
    info["peak_memory_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 1)

    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    info["adapter_mb"] = round(sum(os.path.getsize(p) for p in glob.glob(folder + "/*")) / 1e6)

    FastLanguageModel.for_inference(model)
    samples, made, spent = [], 0, 0
    for r in parts["validation"][:6]:
        ids = tokenizer(prompt_of(r), return_tensors="pt", add_special_tokens=False).to("cuda")
        t = time.time()
        out = model.generate(**ids, max_new_tokens=700, do_sample=True, temperature=1.0, top_p=0.95,
                             eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        spent += time.time() - t
        new = out[0, ids["input_ids"].shape[1]:]
        made += len(new)
        samples.append(dict(id=r["id"], style=r["style"], ai_text=r["ai_text"], human_text=r["human_text"],
                            model_text=tokenizer.decode(new, skip_special_tokens=True), stopped=new[-1].item() == tokenizer.eos_token_id))
    info["generate_tokens_per_s"] = round(made / spent, 1)
    info["stopped_by_itself"] = sum(s["stopped"] for s in samples)
    with open(f"{OUT}/samples_{run['name']}.md", "w", encoding="utf8") as f:
        for s in samples:
            f.write(f"## {s['id']} (stopped: {s['stopped']})\n\n**AI input:** {s['ai_text']}\n\n**Model:** {s['model_text']}\n\n"
                    f"**Human:** {s['human_text']}\n\n---\n\n")
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return info


# %% [markdown]
# ## Run

# %%
def main():
    parts = split_pairs(load_pairs())
    report = dict(split=save_split(parts), runs=[])
    print(json.dumps(report["split"], indent=1), flush=True)
    if not KAGGLE:
        return
    install()
    for run in RUNS:
        report["runs"].append(train(run, parts))
        report["total_s"] = round(time.time() - T0)
        with open(f"{OUT}/train_report.json", "w") as f:  # saved after every model
            json.dump(report, f, indent=2)
        print(json.dumps(report["runs"][-1], indent=1), flush=True)


if __name__ == "__main__":
    main()
