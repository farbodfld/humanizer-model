# %% [markdown]
# # Does the model copy statements and proposals?
#
# This text type is not in the training data. The test measures how much the adapter really rewrites it, and if a cheap setting helps.
#
# 1. Four models write 40 statements and research proposals about invented people, from invented facts.
# 2. The same texts go through the adapter under 5 conditions: another style tag, shorter parts, or both.
# 3. For each condition: how many words stay the same, and are numbers and names still correct?
#
# No real person or private text is used. No detector is used, because the detectors cannot judge this text type.

# %%
import difflib, glob, json, os, random, re, statistics, subprocess, sys, tarfile, time, unicodedata
from concurrent.futures import ThreadPoolExecutor

import requests

T0 = time.time()
os.environ["HF_HOME"] = "/tmp/hf"
KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else os.environ["OUT_DIR"]
TMP = os.environ.get("MODEL_TMP", "/tmp/models")
SEED = 20221130
TEXTS, WORDS = 40, 400
PARALLEL, CTX_PER_REQUEST = 4, 3072
MAX_SECONDS = 6000  # for writing all candidates
CONDITIONS = [("academic", 250), ("academic", 120), ("blog", 250), ("blog", 120), ("opinion", 120)]  # style tag, words per part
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
EMBEDDER = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130")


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
                    "transformers==4.57.6", "sentence-transformers"], check=True)
    code = ("import importlib.metadata as m\n"
            "for p in 'torch unsloth transformers trl peft bitsandbytes accelerate'.split(): print(p, m.version(p))")
    print(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout, flush=True)


# %% [markdown]
# ## Fact checks, the same as for the training pairs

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


def numbers(t):
    t = re.sub(r"\b(" + "|".join(UNITS) + r")\b", lambda m: str(UNITS.index(m[0].lower())), plain(t), flags=re.I)
    t = re.sub(r"\b(\d{1,2}):?00(?=\s?[ap]\.?m)", r"\1", t, flags=re.I)  # 900am, 9:00 AM and 9 am are the same
    found = re.findall(r"\d+(?:[.,:]\d+)*", t)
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
    if overlap(human, ai) > 0.9:
        bad.append("almost_identical")
    return bad


def load_nlp():
    try:
        import spacy
        return spacy.load("en_core_web_sm", exclude=["parser", "lemmatizer"])
    except Exception:
        subprocess.run([sys.executable, "-m", "spacy", "download", "-q", "en_core_web_sm"], check=True)
        import spacy
        return spacy.load("en_core_web_sm", exclude=["parser", "lemmatizer"])


KINDS = ["numbers", "name_lost", "name_added", "quotes", "urls", "length", "extra_text", "almost_identical"]


def problems(source, out, nlp):
    # words that both texts must share, extra headings such as "### Summary", and outputs that never ended
    bad = [k for k in check(source, out["text"], nlp) if k in KINDS] if out["text"] else ["length"]
    if "###" in out["text"] or not out["stopped"]:
        bad.append("extra_text")
    return bad


# %% [markdown]
# ## Invented people and their texts

# %%
FIRST = "Mara Tobias Leila Anders Priya Hugo Selin Marek Aisha Colin Yuna Pavel Rosa Emil Dalia Owen Ines Karim Freya Matteo".split()
LAST = "Halden Voskuil Tarrant Okonedo Brisk Lindqvist Marwood Petrakis Sandoval Ferrow Quillon Adeyra Stanmore Kovalec Dunmere".split()
SCHOOLS = ["Northvale University", "University of Eastmere", "Carrow Institute of Technology", "University of Halbridge",
           "Port Ellan University", "Westmarch University"]
FIELDS = {  # field: (earlier project, tool, measure, topic of the PhD)
    "computer science": ("a search tool for hospital records", "Python and PostgreSQL", "recall", "reliable language models for medical search"),
    "environmental science": ("a study of nitrate levels in farm streams", "R and QGIS", "model fit", "early warning of river pollution"),
    "economics": ("an analysis of rent changes after a transport upgrade", "Stata", "explained variance", "housing costs and commuting"),
    "psychology": ("a memory experiment with older adults", "PsychoPy and R", "test accuracy", "sleep and memory in later life"),
    "mechanical engineering": ("a low-cost test rig for small wind turbines", "MATLAB", "energy yield", "fatigue in turbine blades"),
    "public health": ("a survey of vaccine reminders in rural clinics", "SPSS", "response rate", "text messages and clinic attendance"),
    "education": ("a reading programme for bilingual pupils", "NVivo and Excel", "reading score", "feedback in bilingual classrooms"),
    "history": ("a digital archive of harbour workers' letters", "Omeka and Python", "transcription accuracy", "migration in port cities"),
}
WRITE = {
    "statement": "Write a personal statement of about {n} words for a PhD application, in the first person, using these facts:\n{facts}",
    "proposal": "Write a short PhD research proposal of about {n} words (background, research questions, method, expected "
                "contribution), using these facts:\n{facts}",
}
RULES = "\n\nUse all facts, do not change any name or number, and do not invent new ones. Reply with the text only, as plain text without markdown."


def invent_people():
    rng, rows = random.Random(SEED), []
    names_ = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], 2 * TEXTS)
    fields = sorted(FIELDS)
    for i in range(TEXTS):
        field, (home, target) = fields[i // 2 % len(fields)], rng.sample(SCHOOLS, 2)
        project, tool, measure, topic = FIELDS[field]
        low, year = rng.randint(41, 68), rng.randint(2017, 2023)
        facts = [f"Applicant: {names_[2 * i]}", f"Degree: MSc in {field}, {home}, {year}, final mark {rng.randint(66, 84)}%",
                 f"MSc project: {project}, built with {tool}, on {rng.randint(12, 95) * 10} cases",
                 f"Result: {measure} rose from {low}% to {low + rng.randint(5, 19)}%",
                 f"Work: {rng.choice(['research assistant', 'data analyst', 'project officer'])} for {rng.randint(14, 40)} months",
                 f"PhD topic: {topic}", f"Supervisor: Dr {names_[2 * i + 1]}, {target}"]
        rows.append(dict(id=f"invented-{i:04d}", kind=("statement", "proposal")[i % 2], facts=facts,
                         generator=ORDER[(i // 2) % len(ORDER)], temperature=round(rng.uniform(0.6, 1.0), 2)))
    return rows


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
    prompt = WRITE[row["kind"]].format(n=WORDS, facts="\n".join("- " + x for x in row["facts"])) + RULES
    return dict(row, ai_text=ask(port, prompt, row["temperature"], int(row["id"][-4:])))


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


def write_texts():
    rows, gpus, server = invent_people(), gpu_count(), install_llama()

    def lane(g):
        return [x for m in ORDER[g::gpus] for x in run_model(m, g, server, [r for r in rows if r["generator"] == m])]
    with ThreadPoolExecutor(gpus) as ex:
        done = [x for part in ex.map(lane, range(gpus)) for x in part]
    good = sorted((r for r in done if len(r["ai_text"].split()) >= 200), key=lambda r: r["id"])
    print(len(good), "of", len(rows), "texts usable", flush=True)
    assert len(good) >= 0.8 * len(rows)
    with open(f"{OUT}/invented_texts.jsonl", "w", encoding="utf8") as f:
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
    """3 candidates for r["ai_text"] of every row, one process per GPU."""
    with open("/tmp/generate.py", "w") as f:
        f.write(GENERATE)
    with open("/tmp/source.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    from huggingface_hub import snapshot_download
    snapshot_download("unsloth/Qwen3-8B-Base-unsloth-bnb-4bit")  # once, before both copies need it
    logs = [open(f"{OUT}/generate_{i}.log", "w") for i in range(2)]
    jobs = [subprocess.Popen([sys.executable, "/tmp/generate.py", str(i), OUT, str(MAX_SECONDS), "/tmp/source.jsonl"], stdout=logs[i],
                             stderr=subprocess.STDOUT) for i in range(2)]
    codes = [j.wait() for j in jobs]
    assert codes == [0, 0], f"generation failed {codes}, see the generate logs"
    return [json.loads(x) for i in range(2) for x in open(f"{OUT}/part_{i}.jsonl", encoding="utf8")]


def split_text(text, limit):
    """Consecutive parts of at most about `limit` words. Cuts between paragraphs, inside a long paragraph between sentences."""
    pieces = []
    for p in re.split(r"\n+", text.strip()):
        if len(p.split()) > limit:
            sentences = re.split(r"(?<=[.!?])\s+", p.strip())
            pieces += [(x, " " if i else "\n\n") for i, x in enumerate(sentences)]
        elif p.strip():
            pieces.append((p.strip(), "\n\n"))
    parts = []
    for text, gap in pieces:
        if parts and len(parts[-1].split()) + len(text.split()) <= limit:
            parts[-1] += gap + text
        else:
            parts.append(text)
    if len(parts) > 1 and len(parts[-1].split()) < 40:  # no tiny rest
        parts[-2:] = [parts[-2] + "\n\n" + parts[-1]]
    return parts


def make_parts(texts):
    rows = [dict(id=f"{t['id']}#{style}{limit}#{k}", doc=t["id"], kind=t["kind"], generator=t["generator"], style=style, limit=limit,
                 ai_text=part) for t in texts for style, limit in CONDITIONS for k, part in enumerate(split_text(t["ai_text"], limit))]
    random.Random(SEED).shuffle(rows)  # the same amount of work for both cards, and no condition is last
    return rows


# %% [markdown]
# ## Measure

# %%
def measure(rows):
    """Adds the checks, the share of unchanged words and the similarity of meaning to every candidate."""
    from sentence_transformers import SentenceTransformer
    nlp = load_nlp()
    model = SentenceTransformer(EMBEDDER[0], revision=EMBEDDER[1], device="cuda" if KAGGLE else "cpu")
    v = model.encode([t for r in rows for t in [r["ai_text"]] + [o["text"] for o in r["outputs"]]], batch_size=32,
                     normalize_embeddings=True, show_progress_bar=False)
    i = 0
    for r in rows:
        for k, o in enumerate(r["outputs"], 1):
            o["problems"] = problems(r["ai_text"], o, nlp)
            o["unchanged"] = round(overlap(r["ai_text"], o["text"]), 3)
            o["similarity"] = round(float(v[i] @ v[i + k]), 3)
        i += 1 + len(r["outputs"])


def summary(rows):
    """Uses the first candidate only, so that the choice of the best one does not hide the behaviour."""
    first = [r["outputs"][0] for r in rows]
    size = [len(r["ai_text"].split()) for r in rows]

    def percent(test):
        return round(100 * sum(map(test, first)) / len(first), 1)
    return dict(parts=len(rows), words_unchanged_mean=round(sum(o["unchanged"] * n for o, n in zip(first, size)) / sum(size), 3),
                words_unchanged_median=round(statistics.median(o["unchanged"] for o in first), 3),
                almost_identical_percent=percent(lambda o: "almost_identical" in o["problems"]),
                numbers_wrong_percent=percent(lambda o: "numbers" in o["problems"]),
                names_wrong_percent=percent(lambda o: "name_lost" in o["problems"] or "name_added" in o["problems"]),
                other_fault_percent=percent(lambda o: bool({"length", "extra_text", "quotes", "urls"} & set(o["problems"]))),
                similarity_median=round(statistics.median(o["similarity"] for o in first), 3),
                parts_with_a_good_candidate_percent=round(100 * sum(any(not o["problems"] for o in r["outputs"]) for r in rows) / len(rows), 1))


# %% [markdown]
# ## Run

# %%
def main():
    install()
    texts = write_texts()
    rows = make_parts(texts)
    print(round(time.time() - T0), "s,", len(rows), "parts to rewrite", flush=True)
    rows = write_candidates(rows)
    measure(rows)
    rows.sort(key=lambda r: r["id"])
    with open(f"{OUT}/copy_outputs.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    report = dict(texts=len(texts), median_words=statistics.median(len(t["ai_text"].split()) for t in texts), conditions={
        f"{s}_{n}": summary([r for r in rows if (r["style"], r["limit"]) == (s, n)]) for s, n in CONDITIONS})
    base = [r for r in rows if (r["style"], r["limit"]) == CONDITIONS[0]]
    for key in ("kind", "generator"):
        report["first_condition_by_" + key] = {x: summary([r for r in base if r[key] == x]) for x in sorted({r[key] for r in base})}
    report["total_s"] = round(time.time() - T0)
    with open(f"{OUT}/copy_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
