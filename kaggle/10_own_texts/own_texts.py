# %% [markdown]
# # Our model against an online humanizer
#
# Input: personal test texts written by an LLM, some of them with the output of an online humanizer. They are used for testing only.
#
# 1. Every text is cut into parts of at most about 250 words, because the adapter was trained on short texts.
# 2. Each part goes through the adapter 1, 2 and 3 times. A candidate must keep the facts of the original part.
# 3. The parts are joined again and the detectors score whole texts: original, our rounds, online humanizer.
#
# The input dataset is private and gets deleted after the run. Keep this notebook PRIVATE.

# %%
import difflib, gc, glob, json, os, re, subprocess, sys, time, unicodedata

T0 = time.time()
os.environ["HF_HOME"] = "/tmp/hf"
KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else os.environ["OUT_DIR"]
ROUNDS = 3
MAX_HOURS = 2.0
PART_WORDS, WINDOW_WORDS = 250, 300
os.makedirs(OUT, exist_ok=True)

EMBEDDER = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130")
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


def write_candidates(rows, number):
    """3 candidates for r["ai_text"] of every row, one process per GPU."""
    with open("/tmp/generate.py", "w") as f:
        f.write(GENERATE)
    source = f"/tmp/source_{number}.jsonl"
    with open(source, "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    from huggingface_hub import snapshot_download
    snapshot_download("unsloth/Qwen3-8B-Base-unsloth-bnb-4bit")  # once, before both copies need it
    logs = [open(f"{OUT}/generate_{number}_{i}.log", "w") for i in range(2)]
    jobs = [subprocess.Popen([sys.executable, "/tmp/generate.py", str(i), "/tmp", str(MAX_HOURS * 1800), source], stdout=logs[i],
                             stderr=subprocess.STDOUT) for i in range(2)]
    codes = [j.wait() for j in jobs]
    assert codes == [0, 0], f"generation failed {codes}, see the generate logs"
    done = {r["id"]: r for i in range(2) for r in map(json.loads, open(f"/tmp/part_{i}.jsonl", encoding="utf8"))}
    return [done[r["id"]]["outputs"] for r in rows]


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


def load_documents():
    path = glob.glob("/kaggle/input/**/own_texts.jsonl", recursive=True) or [os.environ["OWN"]]
    return [json.loads(x) for x in open(path[0], encoding="utf8")]


def run_rounds(documents):
    nlp = load_nlp()
    rows = [dict(id=f"{d['id']}#{k}", doc=d["id"], style=d["style"], ai_text=part, rounds=[])
            for d in documents for k, part in enumerate(split_text(d["ai_text"], PART_WORDS))]
    print(len(documents), "texts,", len(rows), "parts", flush=True)
    for number in range(1, ROUNDS + 1):
        outputs = write_candidates([dict(id=r["id"], style=r["style"], ai_text=r["rounds"][-1]["text"] if r["rounds"] else r["ai_text"])
                                    for r in rows], number)
        for r, candidates in zip(rows, outputs):
            for o in candidates:
                o["problems"] = problems(r["ai_text"], o, nlp)  # always against the original text
            before = r["rounds"][-1]["text"] if r["rounds"] else r["ai_text"]
            good = next((o["text"] for o in candidates if not o["problems"]), None)
            r["rounds"].append(dict(text=good or before, changed=good is not None, candidates=candidates))
        print(round(time.time() - T0), "s, round", number, "first candidate ok", sum(not x[0]["problems"] for x in outputs),
              "changed", sum(r["rounds"][-1]["changed"] for r in rows), "of", len(rows), flush=True)
        with open(f"{OUT}/rounds.jsonl", "w", encoding="utf8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return rows


def add_similarity(rows):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDER[0], revision=EMBEDDER[1], device="cuda")
    v = model.encode([t for r in rows for t in [r["ai_text"]] + [x["text"] for x in r["rounds"]]], batch_size=32,
                     normalize_embeddings=True, show_progress_bar=False)
    for i, r in enumerate(rows):
        for k, x in enumerate(r["rounds"], 1):
            x["similarity"] = round(float(v[(ROUNDS + 1) * i] @ v[(ROUNDS + 1) * i + k]), 3)
    with open(f"{OUT}/rounds.jsonl", "w", encoding="utf8") as f:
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
    install()
    documents = load_documents()
    rows = run_rounds(documents)
    add_similarity(rows)
    whole = []
    for d in documents:
        parts = [r for r in rows if r["doc"] == d["id"]]
        texts = dict(ai=d["ai_text"], **{str(k + 1): "\n\n".join(r["rounds"][k]["text"] for r in parts) for k in range(ROUNDS)})
        if d.get("humanized_text"):
            texts["online"] = d["humanized_text"]
        whole.append(dict(id=d["id"], style=d["style"], texts=texts))
    with open(f"{OUT}/own_outputs.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in whole)
    keys, texts = [], []
    for x in whole:
        for key, text in x["texts"].items():
            for window in split_text(text, WINDOW_WORDS):  # the detectors read at most 512 tokens
                keys.append((x["id"], key))
                texts.append(window)
    scores, info = score_texts(texts)
    with open(f"{OUT}/detector_scores.jsonl", "w") as f:
        f.writelines(json.dumps(dict(id=i, text=k, **s)) + "\n" for (i, k), s in zip(keys, scores))
    with open(f"{OUT}/own_report.json", "w") as f:
        json.dump(dict(texts=len(documents), parts=len(rows), precision=info,
                       total_s=round(time.time() - T0)), f, indent=2)
    print(round(time.time() - T0), "s, finished", flush=True)


if __name__ == "__main__":
    main()
