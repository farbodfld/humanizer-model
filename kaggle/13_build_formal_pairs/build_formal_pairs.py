# %% [markdown]
# # Build the AI side for the 3,710 formal human texts
#
# Same method as notebook 03 with these changes:
#
# - A third prompt asks the model to write its own version. In the pilot many rewrites stayed too close to the human text.
# - A rewrite that shares more than 60% of its words in order with the human text is rejected.
# - The meaning of long texts is compared at the beginning and at the end.
# - Different ways to write the same date or time are no longer an error.
# - Two models also look for meaning changes in the humanizer pairs.
#
# Every answer is saved at once. A run that was cut off continues from `raw_answers.jsonl` when the notebook is started again.
#
# Kaggle: two T4 cards. Colab: one T4, with the folder `humanizer_13` in Google Drive (made by `scripts/make_colab_folder.py`).
# On Colab all results are copied to that folder every two minutes. Keep this notebook PRIVATE.

# %%
import collections, difflib, glob, json, os, random, re, shutil, statistics, subprocess, sys, tarfile, threading, time, unicodedata
from concurrent.futures import ThreadPoolExecutor

import requests

T0 = time.time()
SEED = 20221130
DRIVE = os.environ.get("DRIVE_DIR", "")  # permanent folder, only used on Colab
if os.path.isdir("/content") and not os.path.isdir("/kaggle/working"):
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE = "/content/drive/MyDrive/humanizer_13"
    assert os.path.isdir(DRIVE), "the folder humanizer_13 is not in the main folder of Google Drive"
    os.environ["OUT_DIR"] = "/content/out"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ["OUT_DIR"]
TMP = os.environ.get("MODEL_TMP", "/tmp/models")
PARALLEL = 8             # requests handled at once by each model
CTX_PER_REQUEST = 2816   # longest text is about 900 tokens, twice, plus the prompt
MAX_TOKENS = 1200
MAX_OVERLAP = 0.6        # share of equal words in order
MAX_HOURS = 11.0 if DRIVE else 8.0  # after this no new request is sent. On Kaggle it protects the weekly GPU quota
MIN_SIMILARITY = 0.75    # low first limit, the final one is set after reading borderline pairs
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
WEIGHT = {"Qwen3-14B": 5, "phi-4": 3, "Ministral-3-8B-Instruct": 3, "gemma-4-12b-it": 4}  # both cards work about equally long
RETRY = ["Qwen3-14B", "gemma-4-12b-it"]  # best two in the 20-text test
EMBEDDER = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130")

# %% [markdown]
# ## Texts, prompts and who rewrites what

# %%
KEEP = ("Rephrase every sentence: change the wording and the sentence structure clearly, do not only correct small errors. "
        "Keep every fact, number, date and name, and copy direct quotes word for word. Keep the same point of view "
        "(for example \"I\" stays \"I\"). Do not add information and do not explain abbreviations. Keep about the same "
        "length. Reply with the rewritten text only, as plain text without markdown, title or introduction.")
KIND = dict(proposal="research proposal or project summary", essay="essay", email="business email")
PROMPTS = {
    "a": "Rewrite the following text so that it is more polished and reads smoothly. " + KEEP + "\n\n{text}",
    "b": "Rewrite the following text in a formal and professional style. " + KEEP + "\n\n{text}",
    "c": "Below is a passage from a {kind}. Write your own version of it, the way you would normally write such a text yourself: "
         "your own wording, sentence structure and rhythm in every sentence. Say the same things in the same order. "
         "Keep every fact, number, date and name, and copy direct quotes word for word. Keep the same point of view "
         "(for example \"I\" stays \"I\"). Do not add information and do not leave anything out. Keep about the same length. "
         "Reply with the text only, as plain text without markdown, title or introduction.\n\n{text}",
    "judge": "Compare the two texts below. The second text is a rewrite of the first. List every place where the rewrite says something "
             "with a different meaning, loses an important point, or adds a claim that is not in the original. Different wording, tone, "
             "order or length is not a problem. Write one line for each problem, starting with CHANGED, LOST or ADDED, then a short "
             "quote from the rewrite and the reason. If there is no such problem, reply only with: OK\n\n{text}",
}


def read(name, variable):
    path = glob.glob(f"/kaggle/input/**/{name}", recursive=True) or glob.glob(f"{DRIVE or OUT}/{name}") or [os.environ[variable]]
    return [json.loads(x) for x in open(path[0], encoding="utf8")]


def load_items():
    """Give every text a model, a prompt type and a temperature, balanced inside each style."""
    rows = read("formal_human_texts.jsonl", "TEXTS")
    rng, out = random.Random(SEED), []
    combos = [(m, p) for m in ORDER for _ in range(WEIGHT[m]) for p in "abcc"]
    for style in sorted({r["style"] for r in rows}):
        pool = sorted((r for r in rows if r["style"] == style), key=lambda r: (r["n_words"], r["id"]))
        for i in range(0, len(pool), len(combos)):  # texts of similar length are spread over all combinations
            for r, (m, p) in zip(pool[i:i + len(combos)], rng.sample(combos, len(combos))):
                out.append(dict(r, generator=m, prompt_type=p, temperature=round(rng.uniform(0.5, 1.0), 2), attempt=1))
    return out


def load_judge_items():
    """Each humanizer pair is read by both models of the second round."""
    out = []
    for n, r in enumerate(read("humanizer_pairs.jsonl", "HUMANIZER")):
        text = f"### Original:\n{r['ai_text']}\n\n### Rewrite:\n{r['human_text']}"
        for m in RETRY:
            out.append(dict(id=f"judge-{n:04d}", pair_id=r["id"], style="judge", human_text=text, generator=m, prompt_type="judge",
                            temperature=0.0, attempt=2))
    return out


# %% [markdown]
# ## Checks

# %%
UNITS = "zero one two three four five six seven eight nine ten eleven twelve".split()
TALK = re.compile(r"^(sure|certainly|of course|here is|here's|here are)\b|rewritten (version|text)|as an ai\b|let me know if|"
                  r"^\W*(notes|revised|polished)\b.{0,30}:", re.I)
VOICE = re.compile(r"\b(the|this) (author|writer|speaker|sender|narrator)\b", re.I)
NOT_NAMES = set("thanks thank hey hi hello dear regards best sincerely team subject please also however edit re attn colleagues "
                "mr mrs ms dr".split())


PLACEHOLDER = re.compile(r"\[(?!\d)[^\]\n]{2,40}\]")  # "[Your Name]"
URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)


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


MONTH = "jan feb mar apr may jun jul aug sep oct nov dec".split()
MONTHS = r"(jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)(?:uary|ruary|ch|il|ust|ember|ober)?\b\.?"


def same_dates(t):
    """8/15/00, August 15, 2000 and 15 Aug 2000 become the same, and so do 5:30 and 530."""
    def year(y):
        return y if len(y) == 4 else ("19" if int(y) > 40 else "20") + y

    def month(name):
        return f"month{MONTH.index(name[:3].lower()) + 1}"
    t = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4}|\d\d)\b",
               lambda m: f"month{int(m[1])} {int(m[2])} {year(m[3])}" if int(m[1]) <= 12 else m[0], t)
    t = re.sub(r"\b(\d{1,2})/(\d{1,2})\b(?!/)", lambda m: f"month{int(m[1])} {int(m[2])}" if int(m[1]) <= 12 else m[0], t)
    t = re.sub(r"\b" + MONTHS + r"(?=\s+\d)", lambda m: month(m[1]), t, flags=re.I)
    t = re.sub(r"(?<=\d )" + MONTHS, lambda m: month(m[1]), t, flags=re.I)
    return re.sub(r"\b(\d{1,2}):(\d\d)\b", r"\1\2", t)


def numbers(t):
    t = re.sub(r"\b(" + "|".join(UNITS) + r")\b", lambda m: str(UNITS.index(m[0].lower())), plain(t), flags=re.I)
    t = re.sub(r"\b(\d{1,2}):?00(?=\s?[ap]\.?m)", r"\1", t, flags=re.I)  # 900am, 9:00 AM and 9 am are the same
    found = re.findall(r"\d+(?:[.,:]\d+)*", same_dates(t))
    # "one" is mostly not a number ("one of them"), so a lone 1 is ignored
    return {x.replace(",", "") for x in found} - {"1", "0"}


def words(t):
    return re.sub(r"\W+", " ", plain(t)).strip().lower()


def quotes(t):
    # match every pair first, then drop short ones, so text between two quotes is not taken for a quote
    return {words(q) for q in re.findall(r'"([^"\n]*)"', plain(t)) if len(q) >= 12}


def names(t, nlp):
    keep, out = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC"}, set()
    for tok in nlp(plain(t)):
        if tok.ent_type_ in keep and tok.pos_ == "PROPN" and re.match(r"[A-Z][\w-]{2,}", tok.text):
            if tok.text.lower().strip("-") not in NOT_NAMES:
                out.add(tok.text.lower().strip("-"))
    return out


def missing(found, text):
    low = plain(text).lower()
    for short, full in (("us", "united states"), ("uk", "united kingdom"), ("eu", "european union")):
        if re.search(rf"\b{short.upper()}\b|\b{short[0].upper()}\.{short[1].upper()}\.", plain(text)):
            low += " " + full
    low += " " + low.replace(" ", "")  # "Page Maker" and "PageMaker" are the same
    return sorted(w for w in found if (w[:-1] if w.endswith("s") else w) not in low)  # Veteran's / Veterans


def overlap(human, ai):
    return difflib.SequenceMatcher(None, plain(human).split(), plain(ai).split()).ratio()


def urls(t):
    return {u.rstrip(".,;:").lower() for u in URL.findall(plain(t))}


def check(human, ai, nlp):
    bad = []
    if numbers(human) != numbers(ai):
        bad.append("numbers")
    if urls(human) != urls(ai):
        bad.append("urls")
    if any(q not in words(ai) for q in quotes(human)):
        bad.append("quotes")
    if missing(names(human, nlp), ai):
        bad.append("name_lost")
    if missing(names(ai, nlp), human):
        bad.append("name_added")
    if not 0.6 <= len(ai.split()) / len(human.split()) <= 1.6:
        bad.append("length")
    if (TALK.search(plain(ai)) and not TALK.search(plain(human))) or "**" in ai:
        bad.append("assistant_talk_or_markdown")
    if set(PLACEHOLDER.findall(ai)) - set(PLACEHOLDER.findall(human)):
        bad.append("placeholder")
    if VOICE.search(ai) and not VOICE.search(human):
        bad.append("changed_voice")
    if overlap(human, ai) > MAX_OVERLAP:
        bad.append("too_similar")
    return bad


def load_nlp():
    try:
        import spacy
        return spacy.load("en_core_web_sm", exclude=["parser", "lemmatizer"])
    except Exception:
        subprocess.run([sys.executable, "-m", "spacy", "download", "-q", "en_core_web_sm"], check=True)
        import spacy
        return spacy.load("en_core_web_sm", exclude=["parser", "lemmatizer"])


def load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=True)
        from sentence_transformers import SentenceTransformer
    import torch
    model = SentenceTransformer(EMBEDDER[0], revision=EMBEDDER[1], device="cpu")

    def embed(texts):  # on the GPU only while it works, so the LLMs keep the memory
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        model.to("cpu")
        torch.cuda.empty_cache()
        return vectors
    return embed


def judge(rows, nlp, embed):
    """Fill in overlap, similarity and rejected_for."""
    done = [r for r in rows if r["ai_text"]]
    if done:
        def part(text, end):  # the embedding model reads only about 280 words
            w = text.split()
            return " ".join(w[-230:] if end else w[:230])
        sims = []
        for end in (False, True):
            a, b = (embed([part(r[k], end) for r in done]) for k in ("human_text", "ai_text"))
            sims.append((a * b).sum(axis=1))
        for r, x, y in zip(done, *sims):
            r["similarity"] = round(float(min(x, y)), 3)
            r["overlap"] = round(overlap(r["human_text"], r["ai_text"]), 2)
            r["rejected_for"] = check(r["human_text"], r["ai_text"], nlp)
            if r["similarity"] < MIN_SIMILARITY:
                r["rejected_for"].append("low_similarity")
            if r["finish"] == "length":
                r["rejected_for"].append("cut_off")
    for r in rows:
        if not r["ai_text"]:
            r |= dict(similarity=None, overlap=None, rejected_for=["no_answer"])


# %% [markdown]
# ## Run the models with llama.cpp

# %%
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


def rewrite(port, item):
    """One rewrite. A failed request gives an empty answer, so it is retried later instead of stopping the run."""
    row = dict(item, ai_text="", finish="error", tokens=0)
    for _ in range(2):
        if time.time() - T0 > MAX_HOURS * 3600:
            return dict(row, finish="time_limit")
        try:
            r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=600, json=dict(
                messages=[dict(role="user", content=PROMPTS[item["prompt_type"]].format(text=item["human_text"], kind=KIND.get(item["style"], "")))],
                temperature=item["temperature"], top_p=0.95, seed=int(item["id"][-4:]) + item["attempt"], max_tokens=MAX_TOKENS))
            r.raise_for_status()
            j = r.json()
            c = j["choices"][0]
            return dict(row, ai_text=clean(c["message"]["content"] or ""), finish=c["finish_reason"],
                        tokens=j["usage"]["completion_tokens"])
        except (requests.RequestException, KeyError, ValueError):
            time.sleep(2)
    return row


SAVE = threading.Lock()
DONE = {}  # answers of an earlier run that was cut off


def key(r):
    return r["id"], r["generator"], r["prompt_type"], r["attempt"]


def load_done():
    """Read the saved answers, from this session or from an attached output. A half-written last line is skipped."""
    here = f"{OUT}/raw_answers.jsonl"
    earlier = glob.glob("/kaggle/input/**/raw_answers.jsonl", recursive=True)
    if DRIVE:
        earlier += sorted(glob.glob(f"{DRIVE}/raw_answers*.jsonl"))
    for path in earlier + [here] * os.path.exists(here):
        for line in open(path, encoding="utf8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            DONE[key(r)] = r
    with open(here, "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in DONE.values())
    print(len(DONE), "answers from an earlier run", flush=True)


def copy_to_drive():
    """Copy new or changed results. A finished copy replaces the old one, so a cut-off copy cannot damage it."""
    for path in glob.glob(f"{OUT}/*"):
        target = f"{DRIVE}/{os.path.basename(path)}"
        with SAVE:  # no answer is written while the file is read
            data = open(path, "rb").read()
        if not os.path.exists(target) or os.path.getsize(target) != len(data) or open(target, "rb").read() != data:
            with open(target + ".part", "wb") as f:
                f.write(data)
            shutil.move(target + ".part", target)


def keep_copying(stop, every=120):
    while not stop.wait(every):
        try:
            copy_to_drive()
        except OSError as e:  # try again next time
            print("copy to Drive failed:", e, flush=True)


def answer(port, item):
    row = rewrite(port, item)
    if row["ai_text"]:
        with SAVE, open(f"{OUT}/raw_answers.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def run_model(name, gpu, server, items):
    repo, file = MODELS[name]
    attempt = items[0]["attempt"] if items else 0
    old = [DONE[key(x)] for x in items if key(x) in DONE]
    items = [x for x in items if key(x) not in DONE]
    path, port = f"{TMP}/{file}", 8080 + gpu
    info = dict(model=name, gpu=gpu, attempt=attempt, texts=len(items), from_earlier_run=len(old))
    log_path, proc, rows = f"{OUT}/server_{name}_{attempt}.log", None, []
    if not items:
        return info, old
    try:
        t = time.time()
        download(f"https://huggingface.co/{repo}/resolve/main/{file}", path)
        with open(log_path, "w") as log:
            proc = start_server(server, path, gpu, port, log)
        t_load = time.time()
        while True:
            assert proc.poll() is None, "server stopped, see its log"
            assert time.time() - t_load < 400, "server did not start"
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        info["prepare_s"] = round(time.time() - t)
        t = time.time()
        with ThreadPoolExecutor(PARALLEL) as ex:
            rows = list(ex.map(lambda x: answer(port, x), items))
        s = max(time.time() - t, 0.001)
        info |= dict(generate_s=round(s), tokens_per_s=round(sum(r["tokens"] for r in rows) / s, 1), gpu_memory_gb=gpu_memory(gpu))
    except Exception as e:  # one broken model must not waste the run for the others
        info["error"] = f"{type(e).__name__}: {e}"
        rows = [dict(x, ai_text="", finish="error", tokens=0) for x in items]
    finally:
        if proc:
            proc.terminate()
            proc.wait(30)
        if os.path.exists(path):
            os.remove(path)
    info["no_answer"] = sum(not r["ai_text"] for r in rows)
    print(round(time.time() - T0), "s", info, flush=True)
    return info, old + rows


def run_round(names, items, gpus, server):
    """Each GPU works through its own share of the models, one at a time."""
    def lane(g):
        return [run_model(m, g, server, [x for x in items if x["generator"] == m]) for m in names[g::gpus]]
    with ThreadPoolExecutor(gpus) as ex:
        results = [x for part in ex.map(lane, range(gpus)) for x in part]
    return [i for i, _ in results], [r for _, part in results for r in part]


# %% [markdown]
# ## Report

# %%
def rate(rows, key):
    out = {}
    for k in sorted({r[key] for r in rows}):
        part = [r for r in rows if r[key] == k]
        out[k] = dict(texts=len(part), rejected=sum(bool(r["rejected_for"]) for r in part))
        out[k]["rejected_percent"] = round(100 * out[k]["rejected"] / len(part), 1)
    return out


def reasons(rows):
    return dict(collections.Counter(w for r in rows for w in r["rejected_for"]).most_common())


def save(name, rows):
    with open(f"{OUT}/{name}", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main():
    load_done()
    if not DRIVE:
        return build()
    stop = threading.Event()
    copier = threading.Thread(target=keep_copying, args=(stop,), daemon=True)
    copier.start()
    try:
        build()
    finally:
        stop.set()
        copier.join()
        copy_to_drive()
        print("results are in", DRIVE, flush=True)


def build():
    items, gpus = load_items(), gpu_count()
    assert gpus, "no GPU visible"
    nlp, embed = load_nlp(), load_embedder()
    v = embed(["The cat sleeps.", "A cat is sleeping.", "Taxes rose in 1998."])  # fail now, not after an hour of GPU work
    assert (v[0] * v[1]).sum() > (v[0] * v[2]).sum(), "embedding model does not work"
    server = install_llama()
    print("ready after", round(time.time() - T0), "s,", len(items), "texts", flush=True)
    info1, first = run_round(ORDER, items, gpus, server)
    judge(first, nlp, embed)
    save("attempts.jsonl", first)
    failed = [r for r in first if r["rejected_for"]]
    print(round(time.time() - T0), "s, first try rejected", len(failed), reasons(first), flush=True)

    base, again = {x["id"]: x for x in items}, []
    for i, r in enumerate(sorted(failed, key=lambda r: r["id"])):
        others = [m for m in RETRY if m != r["generator"]]
        # an answer that was too close gets the freer prompt, a free answer with wrong facts gets the stricter one
        prompt = "c" if "too_similar" in r["rejected_for"] else "b"
        again.append(dict(base[r["id"]], generator=others[i % len(others)], prompt_type=prompt, attempt=2))
    info2, answers = run_round(RETRY, load_judge_items() + again, gpus, server)
    save("judged_humanizer_pairs.jsonl", [{k: r[k] for k in ("pair_id", "generator", "ai_text", "finish")}
                                          for r in answers if r["style"] == "judge"])
    second = [r for r in answers if r["style"] != "judge"]
    judge(second, nlp, embed)
    rows = first + second
    save("attempts.jsonl", rows)

    pairs = sorted((r for r in rows if not r["rejected_for"]), key=lambda r: r["id"])
    assert len({r["id"] for r in pairs}) == len(pairs), "a text was used twice"
    keys = ["id", "doc_id", "part", "sub_source", "style", "ai_text", "human_text", "source", "generator", "prompt_type", "temperature", "attempt",
            "similarity", "overlap"]
    save("formal_pairs.jsonl", [{k: r[k] for k in keys} for r in pairs])
    lost = [r for r in second if r["rejected_for"]]
    report = dict(
        human_texts=len(items), pairs=len(pairs), lost=len(lost), lost_percent=round(100 * len(lost) / len(items), 1),
        first_try=dict(all=dict(rejected=len(failed), percent=round(100 * len(failed) / len(items), 1)), reasons=reasons(first),
                       by_model=rate(first, "generator"), by_prompt=rate(first, "prompt_type"), by_style=rate(first, "style")),
        second_try=dict(reasons=reasons(second), by_model=rate(second, "generator"), by_prompt=rate(second, "prompt_type")),
        median_overlap_by_prompt={p: statistics.median(r["overlap"] for r in rows if r["prompt_type"] == p and r["ai_text"])
                                  for p in sorted({r["prompt_type"] for r in rows if r["ai_text"]})},
        pairs_by_style=dict(collections.Counter(r["style"] for r in pairs)),
        pairs_by_model=dict(collections.Counter(r["generator"] for r in pairs)),
        median_overlap_by_model={m: statistics.median(r["overlap"] for r in pairs if r["generator"] == m)
                                 for m in sorted({r["generator"] for r in pairs})},
        runs=info1 + info2, total_s=round(time.time() - T0))
    with open(f"{OUT}/pairs_report.json", "w", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    with open(f"{OUT}/borderline_50.md", "w", encoding="utf8") as f:  # lowest similarity of meaning, to choose the limit
        f.write("# 50 pairs with the lowest similarity that passed all other checks\n\n")
        ok = [r for r in rows if r["ai_text"] and not set(r["rejected_for"]) - {"low_similarity"}]
        for r in sorted(ok, key=lambda r: r["similarity"])[:50]:
            f.write(f"## {r['similarity']} {r['id']} ({r['generator']}, {r['prompt_type']})\n\n**Human:** {r['human_text']}\n\n"
                    f"**AI:** {r['ai_text']}\n\n---\n\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
