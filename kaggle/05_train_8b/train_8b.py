# %% [markdown]
# # Phase 4: train Qwen3-8B-Base on the pilot pairs
#
# 1. QLoRA on 801 pairs, up to 2 epochs. The validation loss is measured about four times per epoch.
# 2. The adapter with the lowest validation loss is kept.
# 3. The saved adapter is loaded again and writes 3 candidates for each of the 102 validation texts.
#
# The test part is not used here. Input: the output of the split notebook. Keep this notebook PRIVATE.

# %%
import gc, glob, json, os, random, subprocess, sys, time

T0 = time.time()
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # training uses one card
os.environ["WANDB_DISABLED"] = "true"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ["OUT_DIR"]
SEED = 20221130
MAX_LENGTH = 2048
DROP_STYLE_TAG = 0.2
REPO, REVISION = "unsloth/Qwen3-8B-Base-unsloth-bnb-4bit", "c49b94d0d5bc1c0404c71b2174560e24bd5a1e44"
EPOCHS, BATCH, ACCUMULATE, EVAL_STEPS = 2, 2, 8, 13
CANDIDATES = 3
MAX_HOURS = 2.5  # no new text is started after this, to protect the weekly GPU quota
LORA = dict(r=64, lora_alpha=64, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=SEED,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def load_part(name):
    path = glob.glob(f"/kaggle/input/**/{name}.jsonl", recursive=True) or [f"{os.environ['SPLIT']}/{name}.jsonl"]
    return [json.loads(x) for x in open(path[0], encoding="utf8")]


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
# ## Train

# %%
def train(train_rows, valid_rows):
    from unsloth import FastLanguageModel  # must be imported before transformers
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments

    model, tokenizer = FastLanguageModel.from_pretrained(REPO, revision=REVISION, max_seq_length=MAX_LENGTH, load_in_4bit=True,
                                                         dtype=torch.float16)
    model = FastLanguageModel.get_peft_model(model, **LORA)
    assert tokenizer.eos_token_id is not None and tokenizer.pad_token_id not in (None, tokenizer.eos_token_id)
    data, valid = encode(train_rows, tokenizer, True), encode(valid_rows, tokenizer, False)

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        def pad(key, value):
            return torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch])
        mask = torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])
        return dict(input_ids=pad("input_ids", tokenizer.pad_token_id), attention_mask=mask, labels=pad("labels", -100))

    history, best = [], dict(loss=float("inf"), step=None)

    class KeepBest(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if history and history[-1]["step"] == state.global_step:
                return
            loss = metrics["eval_loss"]
            history.append(dict(step=state.global_step, validation_loss=round(loss, 4), minutes=round((time.time() - T0) / 60, 1)))
            print(history[-1], flush=True)
            if state.global_step and loss < best["loss"]:
                best.update(loss=round(loss, 4), step=state.global_step)
                model.save_pretrained(f"{OUT}/adapter_best")
                tokenizer.save_pretrained(f"{OUT}/adapter_best")

    args = TrainingArguments(
        output_dir="/tmp/run", per_device_train_batch_size=BATCH, per_device_eval_batch_size=2, gradient_accumulation_steps=ACCUMULATE,
        num_train_epochs=EPOCHS, learning_rate=5e-5, lr_scheduler_type="cosine", warmup_steps=5, weight_decay=0.01,
        optim="adamw_8bit", fp16=True, logging_steps=EVAL_STEPS, eval_strategy="steps", eval_steps=EVAL_STEPS, eval_on_start=True,
        save_strategy="no", report_to="none", seed=SEED, remove_unused_columns=False, prediction_loss_only=True, label_names=["labels"])
    trainer = Trainer(model=model, args=args, train_dataset=data, eval_dataset=valid, data_collator=collate, callbacks=[KeepBest()])
    trainer.train()
    trainer.evaluate()  # the last step
    info = dict(history=history, best=best, steps=trainer.state.global_step, train_s=round(time.time() - T0),
                train_loss=[dict(step=x["step"], loss=round(x["loss"], 3)) for x in trainer.state.log_history if "loss" in x],
                peak_memory_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1))
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return info


# %% [markdown]
# ## Write candidates with the saved adapter
#
# The fact checks (numbers, names, quotes) run later on the laptop, so they cost no GPU time.

# %%
def generate(rows):
    from unsloth import FastLanguageModel
    import torch
    model, tokenizer = FastLanguageModel.from_pretrained(f"{OUT}/adapter_best", max_seq_length=MAX_LENGTH, load_in_4bit=True,
                                                         dtype=torch.float16)
    assert any("lora" in n for n, _ in model.named_parameters()), "the adapter was not loaded"
    FastLanguageModel.for_inference(model)
    torch.manual_seed(SEED)
    done = 0
    with open(f"{OUT}/validation_outputs.jsonl", "w", encoding="utf8") as f:
        for r in rows:
            if time.time() - T0 > MAX_HOURS * 3600:
                break
            ids = tokenizer(prompt_of(r), return_tensors="pt", add_special_tokens=False).to("cuda")
            n = ids["input_ids"].shape[1]
            out = model.generate(**ids, max_new_tokens=int(n * 1.6) + 40, do_sample=True, temperature=1.0, top_p=0.95,
                                 num_return_sequences=CANDIDATES, eos_token_id=tokenizer.eos_token_id,
                                 pad_token_id=tokenizer.pad_token_id)
            outputs = [dict(text=tokenizer.decode(o[n:], skip_special_tokens=True).strip(),
                            stopped=bool((o[n:] == tokenizer.eos_token_id).any())) for o in out]
            f.write(json.dumps(dict(r, outputs=outputs), ensure_ascii=False) + "\n")
            f.flush()
            done += 1
    return done


# %% [markdown]
# ## Run

# %%
def main():
    train_rows, valid_rows = load_part("train"), load_part("validation")
    assert not {r["doc_id"] for r in train_rows} & {r["doc_id"] for r in valid_rows}
    print(len(train_rows), "train,", len(valid_rows), "validation", flush=True)
    install()
    report = train(train_rows, valid_rows)
    def save():
        report["total_s"] = round(time.time() - T0)
        with open(f"{OUT}/train_report.json", "w") as f:
            json.dump(report, f, indent=2)
    save()
    print(json.dumps(report, indent=1), flush=True)
    t = time.time()
    report["texts_with_output"] = generate(valid_rows)
    report["generate_s"] = round(time.time() - t)
    save()


if __name__ == "__main__":
    main()
