# %% [markdown]
# # Test of a new input type: written from a list of facts
#
# The pilot input was a rewrite of the human text and did not look like real LLM text to the detectors. Here, for 60 training texts:
#
# 1. A model turns the human text into plain notes (every fact, name, number and opinion).
# 2. The same model writes its own text from the notes, without seeing the human text. Two versions per text.
# 3. The detectors score the new texts, the old pilot rewrite of the same text and the human text.
#
# No text from the test set is used. The facts are checked afterwards on the laptop. Keep this notebook PRIVATE.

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
PER_STYLE = 10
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
EMBEDDER = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130")
ORDER = ["Qwen3-14B", "phi-4", "Ministral-3-8B-Instruct", "gemma-4-12b-it"]  # GPU 0 takes 1 and 3, GPU 1 takes 2 and 4
FALCON = [("tiiuae/falcon-7b", "ec89142b67d748a1865ea4451372db8313ada0d8"),
          ("tiiuae/falcon-7b-instruct", "8782b5c5d8c9290412416618f36a133653e85285")]
NEO = ("EleutherAI/gpt-neo-2.7B", "e24fa291132763e59f4a5422741b424fb5d59056")
MAX_TOKENS = 512  # the limit of the Binoculars authors, used for every score


# %% [markdown]
# ## Notes, then a new text

# %%
KIND = dict(web="web article", email="email", blog="personal blog post", opinion="online opinion post",
            academic="abstract for a research paper", news="article")
NOTES = ("Turn the following {kind} into notes for another writer who will never see it. Start with one line that says who is speaking "
         "(I, we or nobody), to whom, and in what mood. Then write one note per line, each starting with \"- \", in the original order. "
         "Cover everything: facts, opinions, reasons, feelings, questions and small details. Keep every name, number, date and link "
         "exactly as it is, and copy direct quotes word for word in quotation marks. Apart from that use short plain fragments and do "
         "not copy the wording. Do not add anything. Reply with the notes only.\n\n{text}")
WRITE = ("Write a {kind} of about {n} words from the notes below. Use all the information in the notes and nothing else: do not add "
         "facts, names, numbers, examples or conclusions. Keep the speaker given in the first line, but do not mention the notes. Copy "
         "direct quotes word for word. Reply with the text only, as plain text without markdown or title.\n\nNotes:\n{notes}")
ADULT = re.compile(r"\b(cock|aroused?|arousal|fuck\w*|motherfucker|shit|tranny|trannies|naked|sex\w*)\b", re.I)
TALK = re.compile(r"^(sure|certainly|of course|here is|here's|here are)\b|rewritten (version|text)|as an ai\b|let me know if|"
                  r"^\W*(notes|revised|polished)\b.{0,30}:", re.I)


def choose_texts():
    """Same generator as in the pilot pair, so old and new input can be compared text by text."""
    path = glob.glob("/kaggle/input/**/train.jsonl", recursive=True) or [os.environ["TRAIN"]]
    rows = [json.loads(x) for x in open(path[0], encoding="utf8")]
    rng, out = random.Random(SEED), []
    rng.shuffle(rows)
    for s, style in enumerate(sorted(KIND)):
        pool = {m: [r for r in rows if r["style"] == style and r["generator"] == m and not ADULT.search(r["human_text"])] for m in ORDER}
        for i in range(PER_STYLE):
            r = pool[ORDER[(i + 2 * s) % len(ORDER)]].pop()
            out.append(dict(id=r["id"], doc_id=r["doc_id"], style=style, human_text=r["human_text"], old_ai_text=r["ai_text"],
                            generator=r["generator"], temperature=round(rng.uniform(0.6, 1.0), 2)))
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
        messages=[dict(role="user", content=prompt)], temperature=temperature, top_p=0.95, seed=seed, max_tokens=1400))
    r.raise_for_status()
    return clean(r.json()["choices"][0]["message"]["content"] or "")


def write_one(port, row):
    seed, kind, n = int(row["id"][-4:]), KIND[row["style"]], len(row["human_text"].split())
    versions = []
    for k in range(2):
        notes = ask(port, NOTES.format(kind=kind, text=row["human_text"]), 0.2 + 0.3 * k, seed + k)
        versions.append(dict(notes=notes, text=ask(port, WRITE.format(kind=kind, n=n, notes=notes), row["temperature"], seed + k)))
    return dict(row, versions=versions)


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


def write_new():
    rows, gpus, server = choose_texts(), gpu_count(), install_llama()
    def lane(g):
        return [x for m in ORDER[g::gpus] for x in run_model(m, g, server, [r for r in rows if r["generator"] == m])]
    with ThreadPoolExecutor(gpus) as ex:
        done = [x for part in ex.map(lane, range(gpus)) for x in part]
    good = sorted((r for r in done if all(len(v["text"].split()) >= 10 for v in r["versions"])), key=lambda r: r["id"])
    print(len(good), "of", len(rows), "texts usable", flush=True)
    assert len(good) >= 0.8 * len(rows)
    with open(f"{OUT}/fact_input_texts.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in good)
    return good


# %% [markdown]
# ## Similarity with the human text

# %%
def add_similarity(rows):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDER[0], revision=EMBEDDER[1], device="cuda")
    texts = [t for r in rows for t in (r["human_text"], r["old_ai_text"], r["versions"][0]["text"], r["versions"][1]["text"])]
    v = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    for i, r in enumerate(rows):
        old, *new = [round(float(v[4 * i] @ v[4 * i + k]), 3) for k in (1, 2, 3)]
        r["old_similarity"] = old
        for x, s in zip(r["versions"], new):
            x["similarity"] = s
    with open(f"{OUT}/fact_input_texts.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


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
    import importlib.metadata as md
    with open("/tmp/constraints.txt", "w") as f:  # keep the torch build of Kaggle
        f.write(f"torch=={md.version('torch')}\n")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/constraints.txt", "bitsandbytes",
                    "transformers==4.57.6", "sentence-transformers"], check=True)
    rows = write_new()
    add_similarity(rows)
    print(round(time.time() - T0), "s, similarity done", flush=True)
    keys, texts = [], []
    for r in rows:
        for key, text in [("old", r["old_ai_text"]), ("human", r["human_text"]), ("0", r["versions"][0]["text"]), ("1", r["versions"][1]["text"])]:
            keys.append((r["id"], key))
            texts.append(text)
    scores, info = score_texts(texts)
    with open(f"{OUT}/detector_scores.jsonl", "w") as f:
        f.writelines(json.dumps(dict(id=i, text=k, **s)) + "\n" for (i, k), s in zip(keys, scores))
    with open(f"{OUT}/fact_input_report.json", "w") as f:
        json.dump(dict(texts=len(rows), models=dict(collections.Counter(r["generator"] for r in rows)), precision=info,
                       total_s=round(time.time() - T0)), f, indent=2)
    print(round(time.time() - T0), "s, finished", flush=True)


if __name__ == "__main__":
    main()
