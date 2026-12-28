# %% [markdown]
# # Phase 1: collect 1,200 human texts for the pilot
#
# 200 texts for each style: web, email, blog, opinion, academic, news.
# Everything was written before 30 Nov 2022, so these are the training TARGETS.
#
# - CPU only, no GPU quota is used. Internet must be ON.
# - Large datasets are never downloaded whole: only selected parquet row groups
#   or byte ranges are read over HTTP.
# - Keep this notebook and its output PRIVATE (it contains real email text).
#
# Outputs in `/kaggle/working`:
# `pilot_human_texts.jsonl`, `pilot_report.json`, `read_by_hand_30.md`

# %%
import subprocess, sys
try:
    import spacy
    NLP = spacy.load("en_core_web_sm")
except Exception:
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
    import spacy
    NLP = spacy.load("en_core_web_sm")

import collections, csv, hashlib, io, json, os, random, re, statistics, tarfile
from concurrent.futures import ThreadPoolExecutor

import fsspec
import pyarrow.parquet as pq
import requests

SEED = 20221130
PER_STYLE = 200
MIN_WORDS, MAX_WORDS = 30, 400
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT_DIR", ".")
HF = "https://huggingface.co/datasets"
csv.field_size_limit(10**9)

# %% [markdown]
# ## Shared helpers: cleaning, checks, chunking

# %%
STOP = set("the of and to a in is that it for on was with as i be are this have at by not but from or "
           "you he they we his her an had has my she which there their were been if would so about can".split())
BOILER = re.compile(
    r"click here|buy now|free shipping|add to cart|shopping cart|coupon|\d% off|subscribe|sign up|newsletter|"
    r"cookie|privacy policy|terms of (use|service)|all rights reserved|copyright ©|best prices?|order now|"
    r"call us|contact us|our services|lorem ipsum|casino|viagra|payday|essay writing|read more|"
    r"log ?in to|javascript|powered by|posted by|leave a (comment|reply)|share this|hello, users of cmv", re.I)
EXPLICIT = re.compile(r"\b(porn\w*|erotic\w*|blow ?jobs?|masturbat\w*|orgasm\w*|penis|vagina|nudes?|xxx)\b", re.I)
URL = re.compile(r"https?:|www\.|urllink|url_\d|\b\w+\.(com|org|net)\b", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\d$.,])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s./-]{0,2}\d{3}[\s.-]\d{4}(?!\d)|(?<![\d$.,-])\d{3}-\d{4}(?![\d-])|(?<!\d)\d{10}(?!\d)")


def n_words(t):
    return len(t.split())


def normalise(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ").replace("\t", " ")
    t = re.sub(r"[\u200b-\u200f\ufeff\u00ad]", "", t)
    t = re.sub(r"[ ]{2,}", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def problem(t, style):
    """Return the reason to reject a text, or None if it is fine."""
    n = n_words(t)
    if n < MIN_WORDS or n > MAX_WORDS:
        return "length"
    words = re.findall(r"[a-z']+", t.lower())
    if len(words) < 0.75 * n or sum(w in STOP for w in words) < 0.25 * len(words):
        return "not_english_prose"
    if sum(ord(c) > 0x24F and c not in "‘’“”–—…•€™" for c in t) > 0.01 * len(t):
        return "not_english_prose"
    if "\ufffd" in t or "â€" in t or "Ã" in t or re.search(r"<[a-z/][^>]*>|&[a-z]+;|\{\{|\]\]", t):
        return "broken_text"
    if BOILER.search(t):
        return "boilerplate"
    if re.search(r'[.?!]?," "', t):  # MAGE sometimes glues two comments together like this
        return "glued_texts"
    if EXPLICIT.search(t):
        return "explicit"
    if URL.search(t):
        return "url"
    if style != "email" and (EMAIL.search(t) or PHONE.search(t)):
        return "contact_details"
    if re.search(r"(.)\1{5,}", t) or sum(c.isupper() for c in t) > 0.2 * len(t):
        return "shouting_or_noise"
    if len(re.findall(r"[.!?]", t)) < max(1, n / 60):
        return "no_punctuation"
    lines = [x for x in t.split("\n") if x]
    if style != "email" and len(lines) > 3 and sum(n_words(x) < 7 for x in lines) > 0.34 * len(lines):
        return "list_like"
    return None


ABBR = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e|al|Fig|Eq|No|Inc|Ltd|Co|U\.S|[A-Z])\.$")


def sentence_ends(t):
    ends = []
    for m in re.finditer(r"[.!?][\"'”’)]*(?=\s)|\n+", t):
        if m.group().startswith("\n") or not ABBR.search(t[:m.end()][-12:]):
            ends.append(m.start() if m.group().startswith("\n") else m.end())
    return ends + [len(t)]


def chunk(t, rng, start=0):
    """Cut one piece at sentence boundaries. The target length varies so lengths are spread out."""
    lo, hi = rng.choice([(30, 80), (80, 160), (160, 260), (260, 390)])
    target, t, best = rng.randint(lo, hi), t[start:].strip(), None
    for e in sentence_ends(t):
        n = n_words(t[:e])
        if n > MAX_WORDS:
            break
        if n >= MIN_WORDS and t[:e].rstrip()[-1:] in ".!?\"'”’)":
            best = t[:e].strip()
        if n >= target and best:
            break
    return best


class Collector:
    """Applies the checks, drops near duplicates and counts every rejection."""

    def __init__(self, style, source, licence):
        self.style, self.source, self.licence = style, source, licence
        self.rows, self.rejects = [], collections.Counter()
        self.shingles, self.docs = set(), set()

    def add(self, text, doc_id, sub, date):
        why = "no_chunk" if not text else problem(text, self.style)
        if not why and doc_id in self.docs:
            why = "same_document"
        if not why:
            w = re.findall(r"\w+", text.lower())
            sh = {hash(tuple(w[i:i + 5])) for i in range(len(w) - 4)}
            if len(sh & self.shingles) > 0.2 * max(1, len(sh)):
                why = "near_duplicate"
        if why:
            self.rejects[why] += 1
            return False
        self.shingles |= sh
        self.docs.add(doc_id)
        self.rows.append(dict(id="", doc_id=doc_id, style=self.style, human_text=text, source=self.source,
                              sub_source=sub, source_date=date, licence=self.licence, n_words=n_words(text)))
        return True


def get(url, tries=4, **kw):
    for i in range(tries):
        try:
            r = requests.get(url, timeout=60, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise


def row_group(url, rng, columns, group=None):
    """Read one row group of a remote parquet file, not the whole file."""
    with fsspec.open(url, block_size=2**20).open() as f:
        p = pq.ParquetFile(f)
        g = rng.randrange(p.num_row_groups) if group is None else group
        return g, p.read_row_group(g, columns=columns).to_pylist()


def shuffled(rows, rng):
    rows = list(rows)
    rng.shuffle(rows)
    return rows


# %% [markdown]
# ## web: FineWeb, crawls from 2013 to 2021

# %%
WEB_DUMPS = ["CC-MAIN-2013-48", "CC-MAIN-2015-35", "CC-MAIN-2017-26", "CC-MAIN-2019-35", "CC-MAIN-2021-04"]


def collect_web():
    rng = random.Random(f"{SEED}-web")
    c = Collector("web", "HuggingFaceFW/fineweb", "ODC-By 1.0 + Common Crawl terms")
    for dump in WEB_DUMPS:
        url = f"{HF}/HuggingFaceFW/fineweb/resolve/main/data/{dump}/000_00000.parquet"
        _, rows = row_group(url, rng, ["text", "id", "url", "date", "language_score"])
        goal = len(c.rows) + PER_STYLE // len(WEB_DUMPS)
        for r in shuffled(rows, rng):
            if len(c.rows) >= goal:
                break
            if r["date"][:4] > "2021" or r["language_score"] < 0.9:
                c.rejects["date_or_language"] += 1
                continue
            # Start at a real paragraph, not at a menu line or title.
            t = normalise(r["text"])
            starts = [m.start() for m in re.finditer(r"^.+$", t, re.M)
                      if n_words(m.group()) >= 15 and m.group()[0].isupper() and m.group()[-1] in ".!?\"”"]
            c.add(chunk(t, rng, rng.choice(starts[:4])) if starts else None, r["id"], dump, r["date"][:10])
    return c


# %% [markdown]
# ## email: EnronSent (public domain), with personal details replaced
#
# The corpus has no message separators. To avoid gluing two emails together we keep only
# blocks that open with a greeting and close with a name, with no mail header inside.

# %%
ENRON = "https://wstyler.ucsd.edu/files/enronsentv1.tar.gz"  # 25 MB, streamed into memory
GREETING = re.compile(r"^(?:(?:Hi|Hello|Hey|Dear|Good (?:morning|afternoon))\b[^.!?\n]{0,30}|[A-Z][a-z]+(?: [A-Z][a-z]+)?)\s?(?:,|:|-{1,2}|!)$")
HEADER = re.compile(r"^\s*(?:To|Cc|Bcc|From|Sent|Subject|Date|Sent by|Forwarded by)\s*:|@[A-Z]{3,}|-----|_____|"
                    r"\d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}|^\s*>|\b(?:AM|PM)$", re.I)
SIGNOFF = re.compile(r"^(?:-{1,2} ?)?[A-Z][a-z]+(?: [A-Z]\.?)?(?: [A-Z][a-z]+)?$")
NOT_NAMES = set("America American Canada Mexico London Chicago Portland Washington Austin Dallas Denver Calgary "
                "Dynegy Legal Trading Energy Power Gas Risk Credit Global North South East West New San Thanks Regards Best Sincerely Cheers Love Hello Thank Enron All Everyone Team Folks Guys Hi Hey Dear "
                "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April June July August "
                "September October November December Yes No Ok Okay Sorry Attached Agenda Houston Texas California".split())
FIRST = ("Alex Jordan Taylor Morgan Casey Riley Jamie Robin Sam Chris Pat Drew Lee Kim Terry Dana Jesse Kelly Tracy "
         "Shannon Leslie Dale Avery Cameron Quinn Reese Rowan Skyler Blake Corey Devin Emery Harley Kerry Lane Marion "
         "Noel Parker Sage Stacy").split()
LAST = ("Carter Bennett Foster Hughes Morris Palmer Reed Simmons Turner Walsh Barnes Coleman Dixon Ellis Fisher Graham "
        "Harper Jenkins Lawson Mason Norris Owens Porter Rhodes Spencer Tucker Vaughn Wallace Yates Abbott").split()
STREET = re.compile(r"\b\d{1,5} (?:[NSEW]\.? )?(?:[A-Z][a-z]+ ){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd|Court|Ct|Way)\b\.?")
EXTENSION = re.compile(r"\b(?:x|ext\.? ?|extension )\d?-?\d{3,5}\b", re.I)
SENSITIVE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|password|social security|\bssn\b|passport|credit card|account (?:number|#)|"
                       r"diagnos|surgery|cancer|divorce|\battorney|privileged", re.I)


def unwrap(lines):
    """Join lines that were broken only because the mail client wrapped them."""
    out, last = [], 0  # last = length of the previous original line
    for x in lines:
        if out and out[-1] and x and last > 55 and not re.match(r"\s*(?:[-*•]|\d+[.)])", x):
            out[-1] += " " + x
        else:
            out.append(x)
        last = len(x)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def anonymise(text, names, rng):
    """Replace people, phones, addresses and emails. The same name always gets the same substitute."""
    first, last = rng.sample(FIRST, len(FIRST)), rng.sample(LAST, len(LAST))
    mapping = {}

    def give(token, pool):
        if token not in mapping and pool:
            mapping[token] = pool.pop()

    for e in NLP(text).ents:
        if e.label_ != "PERSON":
            continue
        tokens = [x for x in re.findall(r"[A-Z][A-Za-z'’]+", re.sub(r"['’]s\b", "", e.text)) if x not in NOT_NAMES]
        for i, x in enumerate(tokens):
            give(x, last if i and i == len(tokens) - 1 else first)
    for before, x in re.findall(r"(?:\b([A-Z][a-z]+) )?\b([A-Z][A-Za-z]+)\b", text):
        if before in names:
            give(before, first)
        if x in names:
            give(x, last if before in mapping else first)
    lines = text.split("\n")
    for line in (lines[0], lines[-1]):  # greeting and signature
        tokens = [x for x in re.findall(r"\b[A-Z][a-z]+\b", line) if x not in NOT_NAMES and x not in ("Good", "Morning")]
        if n_words(line) <= 4:
            for i, x in enumerate(tokens):
                give(x, last if i and i == len(tokens) - 1 else first)
    if mapping:
        text = re.sub(r"\b(" + "|".join(sorted(map(re.escape, mapping), key=len, reverse=True)) + r")\b",
                      lambda m: mapping[m.group()], text)
    text = EMAIL.sub("name@example.com", text)
    text = PHONE.sub(lambda m: f"{'555-' if len(re.findall(r'[0-9]', m.group())) > 7 else ''}555-01{rng.randint(10, 99)}", text)
    text = EXTENSION.sub(lambda m: f"ext. {rng.randint(1000, 9999)}", text)
    return STREET.sub(lambda m: f"{rng.randint(100, 999)} {rng.choice(['Oak', 'Maple', 'Cedar', 'Elm'])} Street", text)


def collect_email():
    rng = random.Random(f"{SEED}-email")
    c = Collector("email", "EnronSent v1.0", "public domain")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(get(ENRON).content)) as tar:
        for m in tar:
            if re.search(r"/enronsent\d\d$", m.name):
                files[m.name[-11:]] = tar.extractfile(m).read().decode("latin-1")
    assert len(files) == 45, f"expected 45 EnronSent files, got {len(files)}"

    # Words that often stand alone on a line and almost never appear in lower case are names.
    alone, lower = collections.Counter(), collections.Counter()
    for t in files.values():
        alone.update(re.findall(r"^([A-Z][a-z]{2,})\s*$", t, re.M))
        lower.update(re.findall(r"\b[a-z]{3,}\b", t))
    names = {w for w, k in alone.items() if k >= 5 and lower[w.lower()] < k and w not in NOT_NAMES}
    # Mail headers ("Steven J Kean@ECT") and full signatures give the remaining first and last names.
    people = collections.Counter()
    for t in files.values():
        for a, b in re.findall(r"^\s*([A-Z][a-z]+) (?:[A-Z]\.? )?([A-Z][A-Za-z']+)(?:@|/|\s*$)", t, re.M):
            people.update((a, b))
    names |= {w for w, k in people.items() if k >= 2 and len(w) > 2 and lower[w.lower()] < 3 and w not in NOT_NAMES}

    candidates = []
    for name, t in files.items():
        lines, start = t.split("\n"), None
        for i, raw in enumerate(lines):
            x = raw.strip()
            if HEADER.search(raw):
                start = None
            elif GREETING.match(x):
                start = i
            elif start is not None and SIGNOFF.match(x) and x.lstrip("- ").split()[0] not in NOT_NAMES:
                if i - start > 3:
                    candidates.append((name, start, lines[start:i + 1]))
                start = None
            elif start is not None and i - start > 90:
                start = None
    c.rejects["_candidates_found"] = len(candidates)
    for name, line, block in shuffled(candidates, rng):
        if len(c.rows) >= PER_STYLE:
            break
        t = normalise(unwrap([x.strip() for x in block]))
        if re.search(r"=20|=\n|=[0-9A-F]{2}", "\n".join(block)) or SENSITIVE.search(t):
            c.rejects["broken_or_sensitive"] += 1
            continue
        if not MIN_WORDS <= n_words(t) <= MAX_WORDS:
            c.rejects["length"] += 1
            continue
        if n_words(t) < 80 and sum(r["n_words"] < 80 for r in c.rows) >= 0.35 * PER_STYLE:
            c.rejects["enough_short_ones"] += 1
            continue
        c.add(anonymise(t, names, rng), f"{name}:{line}", name, "before 2004")
    return c


# %% [markdown]
# ## blog: Blog Authorship Corpus (posts up to August 2004), adult authors only

# %%
def collect_blog():
    rng = random.Random(f"{SEED}-blog")
    c = Collector("blog", "Blog Authorship Corpus", "non-commercial research only")
    authors = set()
    for part in (0, 1):
        url = f"{HF}/tasksource/blog_authorship_corpus/resolve/refs%2Fconvert%2Fparquet/default/train/000{part}.parquet"
        with fsspec.open(url, block_size=2**20).open() as f:
            p = pq.ParquetFile(f)
            for g in rng.sample(range(p.num_row_groups), min(10, p.num_row_groups)):
                if len(c.rows) >= PER_STYLE * (part + 1) // 2:
                    break
                goal = min(PER_STYLE * (part + 1) // 2, len(c.rows) + 15)
                rows = p.read_row_group(g, columns=["id", "age", "date", "text"]).to_pylist()
                for r in shuffled(rows, rng):
                    if len(c.rows) >= goal:
                        break
                    if r["age"] < 18:
                        c.rejects["author_under_18"] += 1
                        continue
                    if r["id"] in authors:
                        c.rejects["author_already_used"] += 1
                        continue
                    if not re.search(r"200[0-6]$", r["date"].strip()):
                        c.rejects["date"] += 1
                        continue
                    # Runs of spaces mark the lost paragraph breaks of the original post.
                    t = normalise(re.sub(r" {4,}", "\n\n", r["text"].strip()))
                    if c.add(chunk(t, rng), f"blog-{r['id']}", "blogger.com", r["date"].strip()):
                        authors.add(r["id"])
    return c


# %% [markdown]
# ## opinion: MAGE, human rows only
#
# In MAGE label 1 = human and 0 = machine. We check both the label and the `_human` suffix.
# Yelp is left out on purpose: the plan keeps one kind of text unseen for the final test.

# %%
OPINION = {"cmv_human": 80, "eli5_human": 60, "wp_human": 60}


def collect_opinion():
    rng = random.Random(f"{SEED}-opinion")
    c = Collector("opinion", "yaful/MAGE", "Apache-2.0 for the collection, original texts have their own terms")
    url = f"{HF}/yaful/MAGE/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
    with fsspec.open(url, block_size=2**20).open() as f:
        rows = pq.ParquetFile(f).read().to_pylist()
    for r in rows:
        assert (r["label"] == 1) == r["src"].endswith("_human"), f"unexpected label: {r['label']} {r['src']}"
    left = dict(OPINION)
    for r in shuffled(rows, rng):
        if left.get(r["src"], 0) > 0:
            t = normalise(r["text"])
            doc = "mage-" + hashlib.sha1(t.encode()).hexdigest()[:16]
            if c.add(chunk(t, rng), doc, r["src"], "before Nov 2022"):
                left[r["src"]] -= 1
    return c


# %% [markdown]
# ## academic: arXiv abstracts, first posted 2007 to 2021

# %%
def collect_academic():
    rng = random.Random(f"{SEED}-academic")
    c = Collector("academic", "gfissore/arxiv-abstracts-2021", "CC0 1.0 (metadata)")
    fields = collections.Counter()
    for part in list(range(5)) * 2:  # second pass only fills what the first one missed
        url = f"{HF}/gfissore/arxiv-abstracts-2021/resolve/refs%2Fconvert%2Fparquet/default/train/000{part}.parquet"
        _, rows = row_group(url, rng, ["id", "abstract", "categories"])
        goal = min(PER_STYLE, len(c.rows) + PER_STYLE // 5)
        for r in shuffled(rows, rng):
            if len(c.rows) >= goal:
                break
            field = r["categories"][0].split()[0].split(".")[0]
            if fields[field] >= 40:  # stop physics from taking over
                c.rejects["field_full"] += 1
                continue
            t = re.sub(r"\s*\n\s*", " ", r["abstract"].strip())
            if re.search(r"[$\\{}^_]|withdrawn", t):
                c.rejects["latex_or_withdrawn"] += 1
                continue
            m = re.match(r"(?:[a-z-]+(?:\.[A-Z]{2})?/)?(\d\d)(\d\d)", r["id"])
            year = int(m[1]) + (1900 if int(m[1]) > 90 else 2000)
            assert year <= 2021, r["id"]
            if c.add(normalise(t), "arxiv-" + r["id"], field, f"{year}-{m[2]}"):
                fields[field] += 1
    return c


# %% [markdown]
# ## news: RAID, human rows without attacks (news, books, wiki)
#
# train.csv is 11.8 GB, sorted by domain, with the clean human rows first in each domain.
# A binary search with small HTTP range requests finds those rows, so we read about 25 MB.

# %%
RAID = f"{HF}/liamdugan/raid/resolve/main/train.csv"
RAID_ORDER = ["abstracts", "books", "news", "poetry", "recipes", "reddit", "reviews", "wiki"]
_U = r"[0-9a-f]{8}-[0-9a-f-]{27}"
RAID_ROW = re.compile(rf"\n{_U},{_U},{_U},[\w.-]+,\w*,\w*,\w+,(\w+),".encode())


def raid_bytes(offset, n):
    return get(RAID, headers={"Range": f"bytes={offset}-{offset + n - 1}"}).content


def raid_human(domain):
    size = int(get(RAID, headers={"Range": "bytes=0-9"}).headers["Content-Range"].split("/")[1])
    lo, hi, want = 0, size - 60_000, RAID_ORDER.index(domain)
    while hi - lo > 30_000:
        mid = (lo + hi) // 2
        if RAID_ORDER.index(RAID_ROW.search(raid_bytes(mid, 60_000))[1].decode()) < want:
            lo = mid
        else:
            hi = mid
    data = raid_bytes(lo, 8_000_000)
    begin = next(m.start() for m in RAID_ROW.finditer(data) if m[1].decode() == domain) + 1
    names = ["id", "adv_source_id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain",
             "title", "prompt", "generation"]
    rows = []
    for r in csv.DictReader(io.StringIO(data[begin:].decode("utf8", "ignore"), newline=""), fieldnames=names):
        if (r["model"], r["attack"], r["domain"]) != ("human", "none", domain):
            break
        rows.append(r)
    assert len(rows) > 300, f"found only {len(rows)} human rows for {domain}, the file layout may have changed"
    return rows


def collect_news():
    rng = random.Random(f"{SEED}-news")
    c = Collector("news", "liamdugan/raid", "MIT for the collection, original texts have their own terms")
    with ThreadPoolExecutor(3) as ex:
        found = dict(zip(("news", "books", "wiki"), ex.map(raid_human, ("news", "books", "wiki"))))
    for domain, goal in (("news", 80), ("books", 60), ("wiki", 60)):
        end = len(c.rows) + goal
        for r in shuffled(found[domain], rng):
            if len(c.rows) >= end:
                break
            # Wikipedia section titles are glued to the end of a paragraph (". Personal life \n").
            t = re.sub(r"(?<=[.!?)\"”]) +[A-Z][^.!?\n]{0,60}\n", "\n", r["generation"]) if domain == "wiki" else r["generation"]
            c.add(chunk(normalise(t), rng), "raid-" + r["source_id"], domain, "before Nov 2022")
    return c


# %% [markdown]
# ## Run everything, check it, save it

# %%
COLLECT = dict(web=collect_web, email=collect_email, blog=collect_blog,
               opinion=collect_opinion, academic=collect_academic, news=collect_news)


def main(styles=tuple(COLLECT)):
    with ThreadPoolExecutor(len(styles)) as ex:
        done = dict(zip(styles, ex.map(lambda s: COLLECT[s](), styles)))
    rows, report = [], {}
    for s, c in done.items():
        for i, r in enumerate(c.rows):
            r["id"] = f"{s}-{i:04d}"
        rows += c.rows
        w = [r["n_words"] for r in c.rows] or [0]
        report[s] = dict(kept=len(c.rows), words=dict(min=min(w), median=statistics.median(w), max=max(w)),
                         lengths=dict(sorted(collections.Counter(
                             "030-079" if x < 80 else "080-159" if x < 160 else "160-259" if x < 260 else "260-400"
                             for x in w).items())),
                         sub_sources=dict(collections.Counter(r["sub_source"] for r in c.rows)),
                         rejected=dict(c.rejects))
    with open(f"{OUT}/pilot_human_texts.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(f"{OUT}/pilot_report.json", "w", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    rng = random.Random(SEED)
    with open(f"{OUT}/read_by_hand_30.md", "w", encoding="utf8") as f:
        for s in styles:
            for r in rng.sample(done[s].rows, min(5, len(done[s].rows))):
                f.write(f"## {r['id']} ({r['sub_source']}, {r['n_words']} words)\n\n{r['human_text']}\n\n"
                        "Verdict (ok / bad, why): \n\n---\n\n")
    print(json.dumps(report, indent=2))

    # Final checks. The run fails loudly instead of saving a short or leaky set.
    short = {s: len(c.rows) for s, c in done.items() if len(c.rows) != PER_STYLE}
    assert not short, f"styles without exactly {PER_STYLE} texts: {short}"
    assert len({r["doc_id"] for r in rows}) == len(rows), "duplicate documents"
    for r in rows:
        left = [x for x in EMAIL.findall(r["human_text"]) if x != "name@example.com"]
        left += [x for x in PHONE.findall(r["human_text"]) if "555-01" not in x]
        assert not left, f"contact details left in {r['id']}"
    print(f"OK: {len(rows)} texts saved")
    return rows


if __name__ == "__main__":
    ROWS = main(tuple(os.environ["STYLES"].split(",")) if os.environ.get("STYLES") else tuple(COLLECT))
