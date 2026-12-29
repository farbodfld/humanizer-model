# %% [markdown]
# # Phase 5: outputs for the 102 test texts and two AI-text detectors
#
# 1. The trained adapter writes 3 candidates for every test text. Each GPU does half of the texts.
# 2. Binoculars and Fast-DetectGPT score the AI input, the human text and every candidate.
#
# The fact checks and the choice of the candidate run later on the laptop. Keep this notebook PRIVATE.

# %%
import gc, glob, json, os, subprocess, sys, time

T0 = time.time()
os.environ["HF_HOME"] = "/tmp/hf"  # about 46 GB of models, /kaggle/working is too small
KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else os.environ["OUT_DIR"]
MAX_HOURS = 2.0
FALCON = [("tiiuae/falcon-7b", "ec89142b67d748a1865ea4451372db8313ada0d8"),
          ("tiiuae/falcon-7b-instruct", "8782b5c5d8c9290412416618f36a133653e85285")]
NEO = ("EleutherAI/gpt-neo-2.7B", "e24fa291132763e59f4a5422741b424fb5d59056")
MAX_TOKENS = 512  # the limit of the Binoculars authors, used for every score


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
# ## Write the candidates
#
# Runs as a separate program, one copy for each GPU, so that the GPU memory is free again for the detectors.

# %%
GENERATE = r'''
import glob, json, os, sys, time
shard, out_dir, seconds = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
os.environ["CUDA_VISIBLE_DEVICES"] = str(shard)
from unsloth import FastLanguageModel
import torch
T0 = time.time()
test = glob.glob("/kaggle/input/**/test.jsonl", recursive=True)[0]
adapter = glob.glob("/kaggle/input/**/adapter_best/adapter_config.json", recursive=True)[0].rsplit("/", 1)[0]
rows = [json.loads(x) for x in open(test, encoding="utf8")][shard::2]
model, tokenizer = FastLanguageModel.from_pretrained(adapter, max_seq_length=2048, load_in_4bit=True, dtype=torch.float16)
assert any("lora" in n for n, _ in model.named_parameters()), "the adapter was not loaded"
FastLanguageModel.for_inference(model)
torch.manual_seed(20221130 + shard)
with open(f"{out_dir}/part_{shard}.jsonl", "w", encoding="utf8") as f:
    for r in rows:
        assert time.time() - T0 < seconds, "time limit"
        prompt = f"[{r['style']}]\n### Source:\n{r['ai_text'].strip()}\n### Rewrite:\n"  # the same as in training
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        n = ids["input_ids"].shape[1]
        out = model.generate(**ids, max_new_tokens=int(n * 1.6) + 40, do_sample=True, temperature=1.0, top_p=0.95,
                             num_return_sequences=3, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        r["outputs"] = [dict(text=tokenizer.decode(o[n:], skip_special_tokens=True).strip(),
                             stopped=bool((o[n:] == tokenizer.eos_token_id).any())) for o in out]
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
'''


def write_candidates():
    with open("/tmp/generate.py", "w") as f:
        f.write(GENERATE)
    from huggingface_hub import snapshot_download
    snapshot_download("unsloth/Qwen3-8B-Base-unsloth-bnb-4bit")  # once, before both copies need it
    logs = [open(f"{OUT}/generate_{i}.log", "w") for i in range(2)]
    jobs = [subprocess.Popen([sys.executable, "/tmp/generate.py", str(i), OUT, str(MAX_HOURS * 1800)], stdout=logs[i],
                             stderr=subprocess.STDOUT) for i in range(2)]
    codes = [j.wait() for j in jobs]
    assert codes == [0, 0], f"generation failed {codes}, see generate_0.log and generate_1.log"
    rows = [json.loads(x) for i in range(2) for x in open(f"{OUT}/part_{i}.jsonl", encoding="utf8")]
    rows.sort(key=lambda r: r["id"])
    with open(f"{OUT}/test_outputs.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return rows


# %% [markdown]
# ## Detector scores
#
# The formulas follow the published code: Binoculars (BSD-3, ahans30/Binoculars) and Fast-DetectGPT, analytic version
# (MIT, baoguangsheng/fast-detect-gpt).
#
# - Binoculars: LOW means AI. Published limits: 0.9015 (best accuracy) and 0.8536 (very few false alarms).
# - Fast-DetectGPT: HIGH means AI.

# %%
def binoculars(observer, performer, ids):
    """Perplexity of the performer divided by the cross-perplexity of both models. Logits have the shape (tokens, vocabulary)."""
    import torch
    log_q = torch.log_softmax(performer.float(), -1)
    ppl = -log_q[:-1].gather(-1, ids[1:, None]).mean()
    cross = -(torch.softmax(observer.float(), -1) * log_q).sum(-1).mean()
    return (ppl / cross).item()


def fast_detect(reference, scoring, ids):
    """How much more likely the text is than other texts the reference model would write."""
    import torch
    log_s, ref = torch.log_softmax(scoring[:-1].float(), -1), torch.softmax(reference[:-1].float(), -1)
    seen = log_s.gather(-1, ids[1:, None]).squeeze(-1)
    mean = (ref * log_s).sum(-1)
    var = (ref * log_s.square()).sum(-1) - mean.square()
    return ((seen.sum() - mean.sum()) / var.sum().sqrt()).item()


def load(repo, revision, gpu):
    """Half precision as in the published code. If that does not fit on the card, 8 bit."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.float16, device_map={"": gpu})
        with torch.inference_mode():
            model(torch.ones(1, MAX_TOKENS, dtype=torch.long, device=f"cuda:{gpu}"), use_cache=False)
        return model.eval(), "float16"
    except torch.OutOfMemoryError:
        model = None
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, device_map={"": gpu},
                                                 quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    return model.eval(), "8bit"


def score_texts(texts):
    import torch
    from transformers import AutoTokenizer
    scores, info = [{} for _ in texts], {}

    def logits(model, ids, gpu):
        return model(ids[None].to(f"cuda:{gpu}"), use_cache=False).logits[0].to("cuda:0")

    def tokens(tokenizer, text):
        return tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)["input_ids"][0].to("cuda:0")

    tokenizer = AutoTokenizer.from_pretrained(NEO[0], revision=NEO[1])
    model, info["neo"] = load(*NEO, 0)
    with torch.inference_mode():
        for text, s in zip(texts, scores):
            ids = tokens(tokenizer, text)
            x = logits(model, ids, 0)
            s["fast_detect_neo"] = round(fast_detect(x, x, ids), 4)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(round(time.time() - T0), "s, GPT-Neo done", info, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(FALCON[0][0], revision=FALCON[0][1])
    base, info["falcon"] = load(*FALCON[0], 0)
    chat, info["falcon_instruct"] = load(*FALCON[1], 1)
    with torch.inference_mode():
        for text, s in zip(texts, scores):
            ids = tokens(tokenizer, text)
            p, q = logits(base, ids, 0).cpu().float(), logits(chat, ids, 1).cpu().float()  # card 0 has little memory left
            s["binoculars"] = round(binoculars(p, q, ids.cpu()), 4)
            s["fast_detect_falcon"] = round(fast_detect(p, q, ids.cpu()), 4)
            s["tokens"] = len(ids)
    print(round(time.time() - T0), "s, Falcon done", info, flush=True)
    return scores, info


# %% [markdown]
# ## Run

# %%
def main():
    install()
    rows = write_candidates()
    print(round(time.time() - T0), "s,", len(rows), "test texts written", flush=True)
    keys, texts = [], []
    for r in rows:
        for key, text in [("ai", r["ai_text"]), ("human", r["human_text"])] + [(str(i), o["text"]) for i, o in enumerate(r["outputs"])]:
            if len(text.split()) >= 5:  # nothing to score in an empty output
                keys.append((r["id"], key))
                texts.append(text)
    scores, info = score_texts(texts)
    with open(f"{OUT}/detector_scores.jsonl", "w") as f:
        f.writelines(json.dumps(dict(id=i, text=k, **s)) + "\n" for (i, k), s in zip(keys, scores))
    with open(f"{OUT}/evaluate_report.json", "w") as f:
        json.dump(dict(texts=len(rows), scored=len(texts), precision=info, total_s=round(time.time() - T0)), f, indent=2)
    print(round(time.time() - T0), "s, finished", flush=True)


if __name__ == "__main__":
    main()
