# %% [markdown]
# # Positive control: texts that an LLM wrote from scratch
#
# The pilot input was a rewrite of human text, and the detectors could not tell it from human text. Here:
#
# 1. A model makes a one-sentence brief from a human test text, then writes its own text from the brief alone.
# 2. The trained adapter writes 3 candidates for each of these texts.
# 3. The same detectors score the LLM text, the candidates and the human text.
#
# Four models share the texts. Keep this notebook PRIVATE.

# %%
import collections, gc, glob, json, os, random, re, subprocess, sys, tarfile, time, unicodedata
from concurrent.futures import ThreadPoolExecutor

import requests

T0 = time.time()
os.environ["HF_HOME"] = "/tmp/hf"
KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else os.environ["OUT_DIR"]
TMP = os.environ.get("MODEL_TMP", "/tmp/models")
SEED = 20221130
PER_STYLE = 16
PARALLEL, CTX_PER_REQUEST = 4, 3072
MAX_HOURS = 2.0
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

MODELS = {  # 4-bit GGUF files
    "Qwen3-14B": ("Qwen/Qwen3-14B-GGUF", "Qwen3-14B-Q4_K_M.gguf"),
    "phi-4": ("unsloth/phi-4-GGUF", "phi-4-Q4_K_M.gguf"),
    "gemma-4-12b-it": ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf"),
    "Ministral-3-8B-Instruct": ("mistralai/Ministral-3-8B-Instruct-2512-GGUF", "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf"),
}
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13753"
LLAMA_FILES = ["llama-b13753-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b13753-bin-ubuntu-cuda-12.8-x64.tar.gz"]
ORDER = ["Qwen3-14B", "phi-4", "Ministral-3-8B-Instruct", "gemma-4-12b-it"]  # GPU 0 takes 1 and 3, GPU 1 takes 2 and 4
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
# ## Texts written from scratch

# %%
KIND = dict(web="web article", email="email", blog="personal blog post", opinion="online opinion post",
            academic="abstract for a research paper", news="article")
BRIEF = ("Describe the topic and the purpose of the following {kind} in one sentence of at most 30 words. Name the main people, "
         "organisations or places if they matter. Do not copy phrases from it. Reply with the sentence only.\n\n{text}")
WRITE = "Write a {kind} of about {n} words. Reply with the text only, as plain text without markdown or title.\n\nTopic: {brief}"
ADULT = re.compile(r"\b(cock|aroused?|arousal|fuck\w*|motherfucker|shit|tranny|trannies|naked|sex\w*)\b", re.I)
TALK = re.compile(r"^(sure|certainly|of course|here is|here's|here are)\b|rewritten (version|text)|as an ai\b|let me know if|"
                  r"^\W*(notes|revised|polished)\b.{0,30}:", re.I)


def choose_texts():
    path = glob.glob("/kaggle/input/**/test.jsonl", recursive=True) or [os.environ["TEST"]]
    rows = [json.loads(x) for x in open(path[0], encoding="utf8")]
    rng, out = random.Random(SEED), []
    for style in sorted(KIND):
        pool = [r for r in rows if r["style"] == style and not ADULT.search(r["human_text"])]
        for i, r in enumerate(rng.sample(pool, min(PER_STYLE, len(pool)))):
            out.append(dict(id=r["id"], doc_id=r["doc_id"], style=style, human_text=r["human_text"],
                            generator=ORDER[i % len(ORDER)], temperature=round(rng.uniform(0.6, 1.0), 2)))
    return out


def plain(t):
    """Same characters on both sides, so that only real differences count."""
    t = unicodedata.normalize("NFKC", t)
    return t.translate(str.maketrans("‘’“”–—‑", "''\"\"---"))


def clean(t):
    """Remove an introduction line, separators and markdown that a model added around its answer."""
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    first, _, rest = t.partition("\n")
    if rest.strip() and TALK.search(plain(first)) and re.search(r":\W*$", first):
        t = rest.strip()
    t = re.sub(r"^\s*(-{3,}|\*{3,})\s*$", "", t, flags=re.M)
    t = re.sub(r"^#+ +", "", t, flags=re.M)
    t = t.replace("**", "")
    t = re.sub(r"(\*{1,3})(?=\S)([^*\n]+?)(?<=\S)\1", r"\2", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def download(url, path):
    subprocess.run(["curl", "-sfL", "--retry", "4", "-o", path, url], check=True)
    return path


def install_llama():
    with ThreadPoolExecutor(2) as ex:
        paths = list(ex.map(lambda f: download(f"{LLAMA}/{f}", f"{TMP}/{f}"), LLAMA_FILES))
    for p in paths:
        with tarfile.open(p) as t:
            t.extractall(f"{TMP}/llama", filter="data")
        os.remove(p)
    return glob.glob(f"{TMP}/llama/**/llama-server", recursive=True)[0]


def gpu_memory(gpu):
    q = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return round(int(q.stdout) / 1024, 1)


def gpu_count():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True)
    print(q.stdout.strip(), flush=True)
    return len(q.stdout.split("\n")) - 1


def start_server(server, path, gpu, port, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    libs = {os.path.dirname(p) for p in glob.glob(f"{TMP}/llama/**/*.so*", recursive=True)}
    env["LD_LIBRARY_PATH"] = ":".join([*sorted(libs), env.get("LD_LIBRARY_PATH", "")])
    return subprocess.Popen([server, "-m", path, "-ngl", "all", "-np", str(PARALLEL), "-c", str(PARALLEL * CTX_PER_REQUEST),
                             "--reasoning", "off", "--host", "127.0.0.1", "--port", str(port)],
                            stdout=log, stderr=subprocess.STDOUT, env=env)


def ask(port, prompt, temperature, seed):
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=600, json=dict(
        messages=[dict(role="user", content=prompt)], temperature=temperature, top_p=0.95, seed=seed, max_tokens=1200))
    r.raise_for_status()
    return clean(r.json()["choices"][0]["message"]["content"] or "")


def write_one(port, row):
    seed, kind = int(row["id"][-4:]), KIND[row["style"]]
    brief = ask(port, BRIEF.format(kind=kind, text=row["human_text"]), 0.3, seed)
    text = ask(port, WRITE.format(kind=kind, n=max(60, len(row["human_text"].split())), brief=brief), row["temperature"], seed)
    return dict(row, brief=brief, ai_text=text)


def run_model(name, gpu, server, rows):
    repo, file = MODELS[name]
    path, port, proc = f"{TMP}/{file}", 8080 + gpu, None
    download(f"https://huggingface.co/{repo}/resolve/main/{file}", path)
    try:
        with open(f"{OUT}/server_{name}.log", "w") as log:
            proc = start_server(server, path, gpu, port, log)
        t = time.time()
        while True:
            assert proc.poll() is None and time.time() - t < 400, f"{name}: server did not start, see its log"
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        with ThreadPoolExecutor(PARALLEL) as ex:
            done = list(ex.map(lambda r: write_one(port, r), rows))
    finally:
        if proc:
            proc.terminate()
            proc.wait(30)
        if os.path.exists(path):
            os.remove(path)
    print(round(time.time() - T0), "s", name, len(done), "texts", flush=True)
    return done


def write_scratch():
    rows, gpus, server = choose_texts(), gpu_count(), install_llama()
    def lane(g):
        return [x for m in ORDER[g::gpus] for x in run_model(m, g, server, [r for r in rows if r["generator"] == m])]
    with ThreadPoolExecutor(gpus) as ex:
        done = [x for part in ex.map(lane, range(gpus)) for x in part]
    good = sorted((r for r in done if len(r["ai_text"].split()) >= 30), key=lambda r: r["id"])
    print(len(good), "of", len(rows), "texts usable", flush=True)
    assert len(good) >= 0.8 * len(rows)
    with open(f"{OUT}/scratch_texts.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in good)
    return good


# %% [markdown]
# ## Write the candidates with the trained adapter

# %%
GENERATE = r'''
import glob, json, os, sys, time
shard, out_dir, seconds = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
os.environ["CUDA_VISIBLE_DEVICES"] = str(shard)
from unsloth import FastLanguageModel
import torch
T0 = time.time()
test = sys.argv[4]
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


def write_candidates(rows):
    with open("/tmp/generate.py", "w") as f:
        f.write(GENERATE)
    source = f"{OUT}/scratch_texts.jsonl"
    from huggingface_hub import snapshot_download
    snapshot_download("unsloth/Qwen3-8B-Base-unsloth-bnb-4bit")  # once, before both copies need it
    logs = [open(f"{OUT}/generate_{i}.log", "w") for i in range(2)]
    jobs = [subprocess.Popen([sys.executable, "/tmp/generate.py", str(i), OUT, str(MAX_HOURS * 1800), source], stdout=logs[i],
                             stderr=subprocess.STDOUT) for i in range(2)]
    codes = [j.wait() for j in jobs]
    assert codes == [0, 0], f"generation failed {codes}, see generate_0.log and generate_1.log"
    rows = [json.loads(x) for i in range(2) for x in open(f"{OUT}/part_{i}.jsonl", encoding="utf8")]
    rows.sort(key=lambda r: r["id"])
    with open(f"{OUT}/scratch_outputs.jsonl", "w", encoding="utf8") as f:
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
    rows = write_candidates(write_scratch())
    print(round(time.time() - T0), "s,", len(rows), "texts humanized", flush=True)
    keys, texts = [], []
    for r in rows:
        for key, text in [("ai", r["ai_text"]), ("human", r["human_text"])] + [(str(i), o["text"]) for i, o in enumerate(r["outputs"])]:
            if len(text.split()) >= 5:
                keys.append((r["id"], key))
                texts.append(text)
    scores, info = score_texts(texts)
    with open(f"{OUT}/detector_scores.jsonl", "w") as f:
        f.writelines(json.dumps(dict(id=i, text=k, **s)) + "\n" for (i, k), s in zip(keys, scores))
    with open(f"{OUT}/control_report.json", "w") as f:
        json.dump(dict(texts=len(rows), models=dict(collections.Counter(r["generator"] for r in rows)), precision=info,
                       total_s=round(time.time() - T0)), f, indent=2)
    print(round(time.time() - T0), "s, finished", flush=True)


if __name__ == "__main__":
    main()
