# %% [markdown]
# # Train Qwen3-8B-Base with and without humanizer pairs
#
# Two trainings run at the same time, one on each T4, so the comparison costs the GPU quota of one.
#
# | Run | Training data |
# |---|---|
# | `base` | pairs with a human target, plus repeated pairs of them so that both runs have the same number of steps |
# | `humanizer` | the same pairs, plus the humanizer pairs, each used 3 times |
#
# Then both models and the older pilot model write candidates for the same held-out texts. The normal test part is not used here.
# Input: the private training set and the pilot adapter. Keep this notebook PRIVATE.

# %%
import collections, gc, glob, json, os, random, subprocess, sys, threading, time

T0 = float(os.environ.get("START", time.time()))  # the trainings count from the start of the notebook
os.environ["WANDB_DISABLED"] = "true"
KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else os.environ["OUT_DIR"]
TMP = "/tmp" if KAGGLE else os.environ["OUT_DIR"]
SEED = 20221130
MAX_LENGTH = 2048
DROP_STYLE_TAG = 0.2
HUMANIZER_REPEAT = 3
FILL_MIN_WORDS = 250     # repeated pairs of the base run are long texts, like the humanizer pairs
REPO, REVISION = "unsloth/Qwen3-8B-Base-unsloth-bnb-4bit", "c49b94d0d5bc1c0404c71b2174560e24bd5a1e44"
EPOCHS, BATCH, ACCUMULATE, EVALUATIONS = 1, 2, 8, 5
CANDIDATES = 3
TEXTS_PER_STYLE = 12     # validation texts of each style that get candidates
MAX_TRAIN_HOURS = 5.0    # a training that is still running then stops and keeps its adapter
MAX_HOURS = 7.0          # after this no new text is started, to protect the weekly GPU quota
GPU_JOBS = [["base", "pilot"], ["humanizer"]]  # one list for each card, "pilot" only writes candidates
LORA = dict(r=64, lora_alpha=64, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=SEED,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def load_part(name):
    path = glob.glob(f"/kaggle/input/**/{name}.jsonl", recursive=True) or [f"{os.environ['DATA']}/{name}.jsonl"]
    assert len(path) == 1, path
    return [json.loads(x) for x in open(path[0], encoding="utf8")]


# %% [markdown]
# ## Training examples
#
# Plain text, no chat template. The loss counts only the human text and the end token, not the source.

# %%
def rows_for(run):
    human, extra = load_part("train"), load_part("humanizer_train")
    if run == "humanizer":
        return human + extra * HUMANIZER_REPEAT
    long = sorted((r for r in human if len(r["human_text"].split()) >= FILL_MIN_WORDS), key=lambda r: r["id"])
    return human + random.Random(SEED).sample(long, len(extra) * HUMANIZER_REPEAT)


def check_split():
    held = [r for n in ("validation", "humanizer_test") for r in load_part(n)]
    used = [r for n in ("train", "humanizer_train") for r in load_part(n)]
    for key in ("doc_id", "ai_text", "human_text"):
        assert not {r[key] for r in used} & {r[key] for r in held}, f"{key} is in training and held out"


def texts_to_write():
    """The first validation texts of each style, and all held-out texts that an LLM wrote from scratch."""
    count, out = collections.Counter(), []
    for r in load_part("validation"):
        count[r["style"]] += 1
        if count[r["style"]] <= TEXTS_PER_STYLE:
            out.append(dict(r, part="validation"))
    scratch = [dict(r, part="humanizer_test") for r in load_part("humanizer_test")]
    random.Random(SEED).shuffle(out)
    # mixed, so that a stop at the time limit still leaves both kinds
    return [r for pair in zip(out, scratch) for r in pair] + out[len(scratch):] + scratch[len(out):]


def prompt_of(row, with_tag=True):
    return (f"[{row['style']}]\n" if with_tag else "") + f"### Source:\n{row['ai_text'].strip()}\n### Rewrite:\n"


def encode(rows, tokenizer, drop_tags):
    """Return the examples and the ids of the pairs that are too long."""
    rng, out, too_long = random.Random(SEED), [], []
    for r in rows:
        tag = not (drop_tags and rng.random() < DROP_STYLE_TAG)
        source = tokenizer(prompt_of(r, tag), add_special_tokens=False)["input_ids"]
        target = tokenizer(r["human_text"].strip(), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        if len(source) + len(target) > MAX_LENGTH:
            too_long.append(r["id"])
        else:
            out.append(dict(input_ids=source + target, labels=[-100] * len(source) + target))
    assert len(too_long) <= 0.02 * len(rows), f"{len(too_long)} of {len(rows)} pairs are too long"
    return out, too_long


# %% [markdown]
# ## Install

# %%
def install():
    """Keep the torch build of Kaggle, everything else must fit to it. The model is loaded once for both runs."""
    import importlib.metadata as md
    with open("/tmp/constraints.txt", "w") as f:
        for p in ("torch", "torchvision"):
            f.write(f"{p}=={md.version(p)}\n")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/constraints.txt", "unsloth==2026.12.17",
                    "transformers==4.57.6"], check=True)
    code = ("import importlib.metadata as m\n"
            "for p in 'torch unsloth transformers trl peft bitsandbytes accelerate'.split(): print(p, m.version(p))\n"
            f"from huggingface_hub import snapshot_download; snapshot_download({REPO!r}, revision={REVISION!r})")
    subprocess.run([sys.executable, "-c", code], check=True)


# %% [markdown]
# ## Train

# %%
def train(run, folder):
    from unsloth import FastLanguageModel  # must be imported before transformers
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments

    model, tokenizer = FastLanguageModel.from_pretrained(REPO, revision=REVISION, max_seq_length=MAX_LENGTH, load_in_4bit=True,
                                                         dtype=torch.float16)
    model = FastLanguageModel.get_peft_model(model, **LORA)
    assert tokenizer.eos_token_id is not None and tokenizer.pad_token_id not in (None, tokenizer.eos_token_id)
    data, too_long = encode(rows_for(run), tokenizer, True)
    valid, _ = encode(load_part("validation"), tokenizer, False)
    steps = -(-len(data) // (BATCH * ACCUMULATE)) * EPOCHS
    print(f"{len(data)} examples, about {steps} steps, too long: {too_long}", flush=True)

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        def pad(key, value):
            return torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch])
        mask = torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])
        return dict(input_ids=pad("input_ids", tokenizer.pad_token_id), attention_mask=mask, labels=pad("labels", -100))

    history, stopped = [], []

    def save():
        model.save_pretrained(f"{folder}/adapter")
        tokenizer.save_pretrained(f"{folder}/adapter")

    class Watch(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if history and history[-1]["step"] == state.global_step:
                return
            history.append(dict(step=state.global_step, validation_loss=round(metrics["eval_loss"], 4),
                                minutes=round((time.time() - T0) / 60, 1)))
            print(history[-1], flush=True)
            if state.global_step:
                save()  # if the notebook breaks later, the last adapter is still there

        def on_step_end(self, args, state, control, **kwargs):
            if time.time() - T0 > MAX_TRAIN_HOURS * 3600 and not stopped:
                stopped.append(state.global_step)
                control.should_training_stop = True

    every = max(1, -(-steps // EVALUATIONS))
    args = TrainingArguments(
        output_dir=f"{TMP}/run_{run}", per_device_train_batch_size=BATCH, per_device_eval_batch_size=2,
        gradient_accumulation_steps=ACCUMULATE, num_train_epochs=EPOCHS, learning_rate=5e-5, lr_scheduler_type="cosine",
        warmup_steps=5, weight_decay=0.01, optim="adamw_8bit", fp16=True, logging_steps=10, eval_strategy="steps",
        eval_steps=every, eval_on_start=True, save_strategy="no", report_to="none", seed=SEED, remove_unused_columns=False,
        prediction_loss_only=True, label_names=["labels"])
    trainer = Trainer(model=model, args=args, train_dataset=data, eval_dataset=valid, data_collator=collate, callbacks=[Watch()])
    trainer.train()
    trainer.evaluate()
    save()  # the last adapter is used in both runs, so no run gets a better chance by choosing
    info = dict(examples=len(data), too_long=too_long, history=history, steps=trainer.state.global_step,
                stopped_by_time_limit=bool(stopped), minutes=round((time.time() - T0) / 60, 1),
                train_loss=[dict(step=x["step"], loss=round(x["loss"], 3)) for x in trainer.state.log_history if "loss" in x],
                peak_memory_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1))
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return info


# %% [markdown]
# ## Write candidates with a saved adapter
#
# The checks (copied words, numbers, names) run later on the laptop, so they cost no GPU time.

# %%
def generate(adapter, folder):
    from unsloth import FastLanguageModel
    import torch
    model, tokenizer = FastLanguageModel.from_pretrained(adapter, max_seq_length=2 * MAX_LENGTH, load_in_4bit=True,
                                                         dtype=torch.float16)
    assert any("lora" in n for n, _ in model.named_parameters()), "the adapter was not loaded"
    FastLanguageModel.for_inference(model)
    torch.manual_seed(SEED)
    rows, done = texts_to_write(), 0
    with open(f"{folder}/outputs.jsonl", "w", encoding="utf8") as f:
        for r in rows:
            if time.time() - T0 > MAX_HOURS * 3600:
                break
            ids = tokenizer(prompt_of(r), return_tensors="pt", add_special_tokens=False).to("cuda")
            n = ids["input_ids"].shape[1]
            out = model.generate(**ids, max_new_tokens=int(n * 1.6) + 40, do_sample=True, temperature=1.0,
                                 top_p=0.95, num_return_sequences=CANDIDATES, eos_token_id=tokenizer.eos_token_id,
                                 pad_token_id=tokenizer.pad_token_id)
            outputs = [dict(text=tokenizer.decode(o[n:], skip_special_tokens=True).strip(),
                            stopped=bool((o[n:] == tokenizer.eos_token_id).any())) for o in out]
            f.write(json.dumps(dict(r, outputs=outputs), ensure_ascii=False) + "\n")
            f.flush()
            done += 1
    return dict(texts=len(rows), texts_with_output=done)


# %% [markdown]
# ## One job on one card

# %%
def job(run):
    folder = f"{OUT}/{run}"
    os.makedirs(folder, exist_ok=True)
    report, adapter = dict(run=run), f"{folder}/adapter"

    def save():
        with open(f"{folder}/report.json", "w") as f:
            json.dump(report, f, indent=2)
    if run == "pilot":
        found = glob.glob("/kaggle/input/**/adapter_best", recursive=True) or [os.environ.get("PILOT", "")]
        adapter = found[0]
    else:
        report |= train(run, folder)
        save()
    t = time.time()
    report |= generate(adapter, folder)
    report["generate_s"] = round(time.time() - t)
    save()


# %% [markdown]
# ## Run
#
# Each job is its own Python process that sees only one card. The process runs the code of this notebook from a file.

# %%
def own_code():
    if "__file__" in globals():
        return os.path.abspath(__file__)
    path = f"{TMP}/train_formal.py"
    with open(path, "w", encoding="utf8") as f:
        f.write("\n\n".join(In))  # noqa: F821  the cells that ran, including this one
    return path


def run_card(card, jobs, code, failed):
    for name in jobs:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), JOB=name, START=str(T0), PYTHONUNBUFFERED="1", PYTHONUTF8="1")
        p = subprocess.Popen([sys.executable, code], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf8", errors="replace")
        with open(f"{OUT}/{name}.log", "w", encoding="utf8") as f:
            for line in p.stdout:
                f.write(line)
                if "%|" not in line:  # no progress bars
                    print(f"[{name}] {line}", end="", flush=True)
        if p.wait():
            failed.append(name)


def main():
    check_split()
    for run in ("base", "humanizer"):
        rows = rows_for(run)
        print(run, len(rows), "examples,", sum(len(r["human_text"].split()) for r in rows), "target words", flush=True)
    print(len(texts_to_write()), "texts to write", flush=True)
    if KAGGLE:
        cards = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
        assert cards == 2, f"{cards} cards, this notebook needs 2"
        assert glob.glob("/kaggle/input/**/adapter_best", recursive=True), "the pilot adapter is missing"
        install()
    code, failed = own_code(), []
    threads = [threading.Thread(target=run_card, args=(i, jobs, code, failed)) for i, jobs in enumerate(GPU_JOBS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(round((time.time() - T0) / 3600, 2), "hours", flush=True)
    assert not failed, f"failed: {failed}"


if __name__ == "__main__":
    job(os.environ["JOB"]) if "JOB" in os.environ else main()
