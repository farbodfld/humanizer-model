# %% [markdown]
# # Phase 2, step 1: test four models on 20 texts
#
# Questions: does each model fit on one T4, how fast is it, and does it keep the facts?
# All models get the same 20 human texts, prompts and temperatures.
# Each GPU runs one model at a time. Keep this notebook PRIVATE.
#
# - Kaggle: two T4 cards, the texts come from the first notebook.
# - Colab: choose a T4 GPU runtime, press Run all, upload `pilot_human_texts.jsonl`
#   when asked. The results are downloaded as a zip file at the end.

# %%
import collections, difflib, glob, json, os, random, re, subprocess, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor

import requests

T0 = time.time()
SEED = 20221130
COLAB = "google.colab" in sys.modules
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content/results" if COLAB else os.environ["OUT_DIR"]
TMP = os.environ.get("MODEL_TMP", "/tmp/models")
PARALLEL = 4            # requests handled at once by each model
CTX_PER_REQUEST = 3072  # enough for a 400-word text, notes and the answer
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
TEXTS = os.environ.get("TEXTS", "")
if COLAB:  # ask for the file first, before any long download
    from google.colab import files
    TEXTS = "/content/" + next(iter(files.upload()))

MODELS = {  # 4-bit GGUF files
    "Qwen3-14B": ("Qwen/Qwen3-14B-GGUF", "Qwen3-14B-Q4_K_M.gguf"),
    "phi-4": ("unsloth/phi-4-GGUF", "phi-4-Q4_K_M.gguf"),
    "gemma-4-12b-it": ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf"),
    "Ministral-3-8B-Instruct": ("mistralai/Ministral-3-8B-Instruct-2512-GGUF", "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf"),
}
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13753"
LLAMA_FILES = ["llama-b13753-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b13753-bin-ubuntu-cuda-12.8-x64.tar.gz"]

# %% [markdown]
# ## The 20 texts and the prompts

# %%
PER_STYLE = dict(web=4, email=4, blog=3, opinion=3, academic=3, news=3)
KEEP = ("Keep every fact, number, date, name and direct quote exactly as it is. Do not add new information. "
        "Keep about the same length. Reply with the rewritten text only.")
PROMPTS = {
    "a": "Rewrite the following text so that it is more polished and reads smoothly. " + KEEP + "\n\n{text}",
    "b": "Rewrite the following text in a formal and professional style. " + KEEP + "\n\n{text}",
    "c1": "Summarise the following text as detailed bullet-point notes. Include every fact, number, date, name and "
          "direct quote. Reply with the notes only.\n\n{text}",
    "c2": "Write a well-structured {kind} of about {n} words from these notes. Use every fact, number, date, name and "
          "quote exactly as given and add nothing else. Reply with the text only.\n\n{notes}",
}
KIND = dict(web="web article", email="email", blog="blog post", opinion="opinion post", academic="abstract", news="article")


def choose_texts():
    path = glob.glob("/kaggle/input/**/pilot_human_texts.jsonl", recursive=True) or [TEXTS]
    rows = [json.loads(x) for x in open(path[0], encoding="utf8")]
    rng, out = random.Random(SEED), []
    for style, k in PER_STYLE.items():
        pool = sorted((r for r in rows if r["style"] == style), key=lambda r: r["n_words"])
        for i in range(k):  # one text from each length band
            out.append(rng.choice(pool[i * len(pool) // k:(i + 1) * len(pool) // k]))
    types = ["a"] * 9 + ["b"] * 8 + ["c"] * 3
    rng.shuffle(types)
    return [dict(r, prompt_type=t, temperature=round(rng.uniform(0.5, 1.0), 2)) for r, t in zip(out, types)]


# %% [markdown]
# ## Fact checks (first version of the pair filters)
#
# Embedding similarity is not part of this test. It is added when all pairs are built.

# %%
UNITS = "zero one two three four five six seven eight nine ten eleven twelve".split()
TALK = re.compile(r"^(sure|certainly|of course|here is|here's|here are)\b|rewritten (version|text)|as an ai|let me know if|"
                  r"^\W*(notes|revised|polished)\b.{0,30}:", re.I)


def numbers(t):
    t = re.sub(r"\b(" + "|".join(UNITS) + r")\b", lambda m: str(UNITS.index(m[0].lower())), t, flags=re.I)
    found = re.findall(r"\d+(?:[.,:]\d+)*", t)
    # "one" is mostly not a number ("one of them"), so a lone 1 is ignored
    return {x.replace(",", "") for x in found} - {"1", "0"}


def quotes(t):
    t = t.replace("“", '"').replace("”", '"')
    return {re.sub(r"\W+", " ", q).strip().lower() for q in re.findall(r'"([^"\n]{12,}?)"', t)}


def names(t, nlp):
    keep = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC"}
    return {w for e in nlp(t).ents if e.label_ in keep for w in re.findall(r"[A-Z][\w'’-]{2,}", e.text)}


def check(human, ai, nlp):
    bad = []
    if numbers(human) != numbers(ai):
        bad.append("numbers")
    flat = re.sub(r"\W+", " ", ai).lower()
    if any(q not in flat for q in quotes(human)):
        bad.append("quotes")
    low_h, low_a = human.lower(), ai.lower()
    if any(w.lower() not in low_a for w in names(human, nlp)) or any(w.lower() not in low_h for w in names(ai, nlp)):
        bad.append("names")
    if not 0.6 <= len(ai.split()) / len(human.split()) <= 1.6:
        bad.append("length")
    if TALK.search(ai) or "<think>" in ai or "**" in ai:
        bad.append("assistant_talk_or_markdown")
    if difflib.SequenceMatcher(None, human.split(), ai.split()).ratio() > 0.9:
        bad.append("almost_identical")
    return bad


# %% [markdown]
# ## Run one model with llama.cpp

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


def ask(port, prompt, temperature, seed):
    r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=600, json=dict(
        messages=[dict(role="user", content=prompt)], temperature=temperature, top_p=0.95, seed=seed, max_tokens=1200))
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"].strip(), j["usage"]["completion_tokens"], j["choices"][0]["finish_reason"]


def rewrite(port, item):
    seed, temp, text = int(item["id"][-4:]), item["temperature"], item["human_text"]
    if item["prompt_type"] != "c":
        return ask(port, PROMPTS[item["prompt_type"]].format(text=text), temp, seed)
    notes, n1, _ = ask(port, PROMPTS["c1"].format(text=text), temp, seed)
    ai, n2, why = ask(port, PROMPTS["c2"].format(kind=KIND[item["style"]], n=item["n_words"], notes=notes), temp, seed)
    return ai, n1 + n2, why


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


def run_model(name, gpu, server, items):
    repo, file = MODELS[name]
    path, port, info = f"{TMP}/{file}", 8080 + gpu, dict(model=name, gpu=gpu)
    log_path, proc = f"{OUT}/server_{name}.log", None
    try:
        t = time.time()
        download(f"https://huggingface.co/{repo}/resolve/main/{file}", path)
        info["download_s"] = round(time.time() - t)
        t = time.time()
        with open(log_path, "w") as log:
            proc = start_server(server, path, gpu, port, log)
        while True:
            assert proc.poll() is None, "server stopped, see its log"
            assert time.time() - t < 300, "server did not start in 5 minutes"
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        info["load_s"] = round(time.time() - t)
        t = time.time()
        with ThreadPoolExecutor(PARALLEL) as ex:
            answers = list(ex.map(lambda x: rewrite(port, x), items))
        s = time.time() - t
        info |= dict(generate_s=round(s), tokens=sum(a[1] for a in answers), tokens_per_s=round(sum(a[1] for a in answers) / s, 1),
                     hours_for_1200=round(s / len(items) * 1200 / 3600, 2), gpu_memory_gb=gpu_memory(gpu),
                     cut_off=sum(a[2] == "length" for a in answers))
        rows = [dict(id=x["id"], doc_id=x["doc_id"], style=x["style"], ai_text=a[0], human_text=x["human_text"],
                     source=x["source"], generator=name, prompt_type=x["prompt_type"], temperature=x["temperature"])
                for x, a in zip(items, answers)]
    except Exception as e:  # one broken model must not waste the run for the others
        info["error"], rows = f"{type(e).__name__}: {e}", []
    finally:
        if proc:
            proc.terminate()
            proc.wait(30)
        if os.path.exists(path):
            os.remove(path)
    print(info, flush=True)
    return info, rows


# %% [markdown]
# ## Run all four and save

# %%
def main():
    items, gpus = choose_texts(), gpu_count()
    assert gpus, "no GPU visible: choose a T4 GPU runtime"
    server = install_llama()
    print("ready after", round(time.time() - T0), "s", flush=True)
    order = list(MODELS)
    with ThreadPoolExecutor(gpus) as ex:  # each GPU works through its own share of the models
        lanes = list(ex.map(lambda g: [run_model(m, g, server, items) for m in order[g::gpus]], range(gpus)))
    results = [x for lane in lanes for x in lane]
    print("GPU work finished after", round(time.time() - T0), "s", flush=True)

    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        subprocess.run([sys.executable, "-m", "spacy", "download", "-q", "en_core_web_sm"], check=True)
        import spacy
        nlp = spacy.load("en_core_web_sm")
    rows = []
    for info, part in results:
        for r in part:
            r["rejected_for"] = check(r["human_text"], r["ai_text"], nlp)
        info["passed"] = sum(not r["rejected_for"] for r in part)
        info["rejected_for"] = dict(collections.Counter(w for r in part for w in r["rejected_for"]))
        rows += part
    with open(f"{OUT}/model_test.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(f"{OUT}/model_test_report.json", "w", encoding="utf8") as f:
        json.dump(dict(total_s=round(time.time() - T0), models=[i for i, _ in results]), f, indent=2)
    with open(f"{OUT}/model_test_side_by_side.md", "w", encoding="utf8") as f:
        for x in items:
            f.write(f"## {x['id']} (prompt {x['prompt_type']}, temperature {x['temperature']})\n\n**Human:** {x['human_text']}\n\n")
            for r in rows:
                if r["id"] == x["id"]:
                    f.write(f"**{r['generator']}** [{', '.join(r['rejected_for']) or 'passed'}]: {r['ai_text']}\n\n")
            f.write("---\n\n")
    print(json.dumps([i for i, _ in results], indent=2))
    failed = [i["model"] for i, _ in results if "error" in i]
    print("total", round(time.time() - T0), "s. Failed models:", failed or "none")
    if COLAB:
        import shutil
        files.download(shutil.make_archive("/content/model_test_results", "zip", OUT))


if __name__ == "__main__":
    main()
