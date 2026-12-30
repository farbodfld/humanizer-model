# %% [markdown]
# # Formal human texts: proposals, essays and email
#
# More human TARGETS for the next training set, all written before 30 Nov 2022.
#
# - proposal: full grant proposals printed in the journal RIO (CC BY 4.0) and NSF award abstracts from 2003 to 2021
# - essay: PERSUADE 2.0, only the two highest scores (CC BY 4.0)
# - email: EnronSent business email with personal details replaced (public domain)
#
# CPU only. Texts of the pilot are not taken again. `doc_id` names the document, so parts of one document can stay together
# in the train/test split. Keep this notebook and its output PRIVATE.

# %%
import subprocess, sys
try:
    import spacy
    NLP = spacy.load("en_core_web_sm")
except Exception:
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
    import spacy
    NLP = spacy.load("en_core_web_sm")

try:
    from spellchecker import SpellChecker
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyspellchecker"], check=True)
    from spellchecker import SpellChecker

import collections, csv, glob, html, io, json, os, random, re, statistics, tarfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import fsspec
import pyarrow.parquet as pq
import requests

SEED = 20221130
# About 15% more than needed (1,300 / 900 / 900), because some pairs fail the later checks.
GOAL = dict(proposal=1550, essay=1080, email=1080)
NEED = dict(proposal=1300, essay=900, email=900)
MIN_WORDS, MAX_WORDS = 50, 500
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT_DIR", ".")
HF = "https://huggingface.co/datasets"
csv.field_size_limit(10**9)

# %% [markdown]
# ## Shared helpers: cleaning, checks, cutting (from notebook 01)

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


def pieces(t, rng, lengths=((120, 220), (220, 340), (340, 480))):
    """Cut a long text into consecutive pieces at sentence boundaries."""
    out, ends, start = [], sentence_ends(t), 0
    while start < len(t):
        target, best = rng.randint(*rng.choice(lengths)), None
        for e in ends:
            if e <= start:
                continue
            n = n_words(t[start:e])
            if n > MAX_WORDS:
                break
            if n >= MIN_WORDS and t[start:e].rstrip()[-1:] in ".!?\"'”’)":
                best = e
            if n >= target and best:
                break
        if not best:
            break
        out.append(t[start:best].strip())
        start = best
    return out


def shingles(text):
    w = re.findall(r"\w+", text.lower())
    return {hash(tuple(w[i:i + 5])) for i in range(len(w) - 4)}


PILOT = [json.loads(x) for p in glob.glob(os.environ.get("PILOT", "/kaggle/input/**/pilot_human_texts.jsonl"), recursive=True)
         for x in open(p, encoding="utf8")]
assert len(PILOT) == 1200, f"pilot texts not found ({len(PILOT)})"
PILOT_DOCS = {r["doc_id"] for r in PILOT}
PILOT_SHINGLES = {x for r in PILOT for x in shingles(r["human_text"])}


class Collector:
    """Applies the checks, drops near duplicates and counts every rejection."""

    def __init__(self, style, source, licence):
        self.style, self.source, self.licence = style, source, licence
        self.rows, self.rejects = [], collections.Counter()
        self.shingles, self.docs = set(PILOT_SHINGLES), set()

    def add(self, text, doc_id, sub, date, part=0):
        why = "no_chunk" if not text else problem(text, self.style)
        if not why and ((doc_id, part) in self.docs or doc_id in PILOT_DOCS):
            why = "same_document"
        if not why:
            sh = shingles(text)
            if len(sh & self.shingles) > 0.2 * max(1, len(sh)):
                why = "near_duplicate"
        if why:
            self.rejects[why] += 1
            return False
        self.shingles |= sh
        self.docs.add((doc_id, part))
        self.rows.append(dict(id="", doc_id=doc_id, part=part, style=self.style, human_text=text, source=self.source,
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
# ## proposal: RIO journal and NSF award abstracts

# %%
OGRANTS = "https://codeload.github.com/weecology/ogrants/tar.gz/refs/heads/main"  # list of open proposals, CC0
RIO = "https://riojournal.com/article/{}/download/xml/"
PER_PROPOSAL = 10
SKIP_SECTION = re.compile(r"reference|budget|acknowledg|author contrib|conflict|funding|letter|appendix|supplement|abbrev|keyword|"
                          r"curriculum|biograph|review|team|personnel|table|ethic", re.I)


def rio_sections(xml):
    """Paragraphs of every section, without tables, figures, lists and formulas."""
    body = ET.fromstring(xml).find("body")
    for sec in body.iter("sec"):
        title = sec.find("title")
        title = "".join(title.itertext()).strip() if title is not None else ""
        if SKIP_SECTION.search(title):
            continue
        good = []
        for p in sec.findall("p"):
            if any(p.find(f".//{tag}") is not None for tag in ("table-wrap", "fig", "list", "disp-formula", "inline-formula")):
                continue
            t = re.sub(r"\s+", " ", "".join(p.itertext())).strip()
            if n_words(t) >= 15 and t[-1:] in ".!?":
                good.append(t)
        if good:
            yield "\n\n".join(good)


def collect_rio(c, rng):
    ids = []
    with tarfile.open(fileobj=io.BytesIO(get(OGRANTS).content)) as tar:
        for m in tar:
            if "/_grants/" in m.name and m.isfile():
                t = tar.extractfile(m).read().decode("utf8", "ignore")
                year, doi = re.search(r"^year:\s*(\d{4})", t, re.M), re.search(r"10\.3897/rio\.\d+\.e(\d+)", t)
                if year and doi and int(year[1]) <= 2021:
                    ids.append((doi[1], year[1]))
    ids = sorted(set(ids))
    with ThreadPoolExecutor(3) as ex:
        found = list(ex.map(lambda x: get(RIO.format(x[0])).content, ids))
    for (number, year), xml in zip(ids, found):
        if b"creativecommons.org/licenses/by/4.0" not in xml:
            c.rejects["rio_licence"] += 1
            continue
        parts = [p for s in rio_sections(xml) for p in pieces(normalise(s), rng)]
        n = 0
        for k, p in enumerate(shuffled(parts, rng)):
            if n_words(p) < 100:
                c.rejects["rio_short_rest"] += 1
                continue
            n += n < PER_PROPOSAL and c.add(p, f"rio-{number}", "rio", year, k)
    for r in c.rows:
        r.update(source="RIO journal", licence="CC BY 4.0")


NSF = f"{HF}/davidheineman/nsf-awards/resolve/main/data/train-0000{{}}-of-00006.parquet"
NSF_NOTE = re.compile(r"\s*This award (?:reflects NSF'?s|is funded in whole|was (?:made|co-?funded)|is (?:jointly|co-?funded))[^\n]*", re.I)


def nsf_rows(job):
    part, seed = job
    rng, rows = random.Random(seed), []
    with fsspec.open(NSF.format(part), block_size=2**20).open() as f:
        p = pq.ParquetFile(f)
        for g in rng.sample(range(p.num_row_groups), 10):
            cols = ["awd_id", "awd_min_amd_letter_date", "awd_istr_txt", "dir_abbr", "awd_abstract_narration"]
            rows.append(p.read_row_group(g, columns=cols).to_pylist())
    return rows


def collect_proposal():
    rng = random.Random(f"{SEED}-proposal")
    c = Collector("proposal", "NSF award abstracts", "US government website text")
    collect_rio(c, rng)
    with ThreadPoolExecutor(6) as ex:
        groups = [g for part in ex.map(nsf_rows, [(k, f"{SEED}-{k}") for k in range(6)]) for g in part]
    rows = [r for g in groups for r in rng.sample(g, min(len(g), 400))]
    field, years = collections.Counter(), collections.Counter()
    need = GOAL["proposal"] - len(c.rows)
    for r in shuffled(rows, rng):
        if len(c.rows) >= GOAL["proposal"]:
            break
        date, t = r["awd_min_amd_letter_date"] or "", r["awd_abstract_narration"] or ""
        if not "2003" <= date[:4] <= "2021" or not t:
            c.rejects["nsf_date_or_empty"] += 1
            continue
        if field[r["dir_abbr"]] >= 0.22 * need or years[date[:4]] >= 0.12 * need:
            c.rejects["nsf_field_or_year_full"] += 1
            continue
        t = html.unescape(re.sub(r"\s*<br ?/?>\s*", "\n", t))
        t = re.sub(r"^\s*(?:project )?(?:abstract|summary)\s*[:.-]?\s*(?=[A-Z])", "", normalise(NSF_NOTE.sub("", t)), flags=re.I)
        t = re.sub(r"(?<=[.!?])\n+(?=[A-Z])", "\n\n", t)
        if re.search(r"[$\\{}^]|--------|\?\?|\S\?\S|[a-z][.,][A-Z][a-z]", t):  # formulas, lost characters, glued sentences
            c.rejects["nsf_broken_or_formula"] += 1
            continue
        if n_words(t) < 80:
            c.rejects["nsf_short"] += 1
            continue
        if n_words(t) > MAX_WORDS:
            cut = pieces(t, rng, ((220, 340), (340, 480)))
            t = cut[0] if cut else ""
        if c.add(t, "nsf-" + r["awd_id"], r["dir_abbr"] or "other", date):
            field[r["dir_abbr"]] += 1
            years[date[:4]] += 1
    return c


# %% [markdown]
# ## essay: PERSUADE 2.0, scores 5 and 6 of 6

# %%
PERSUADE = "https://drive.usercontent.google.com/download?id=13phHyDzIsb0MHyJr6q-B-qIa9P2tM135&export=download&confirm=t"  # link in the official README


def read_persuade():
    """The file has one row per discourse element. Keep one row per essay and no personal fields."""
    essays, limit = {}, int(os.environ.get("ESSAY_LIMIT", 10**9))
    with requests.get(PERSUADE, stream=True, timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        r.raw.auto_close = False  # otherwise the text reader fails at the end of the file
        for x in csv.DictReader(io.TextIOWrapper(io.BufferedReader(r.raw, 2**20), encoding="utf8", newline="")):
            if x["essay_id_comp"] not in essays:
                essays[x["essay_id_comp"]] = (x["full_text"], x["holistic_essay_score"], x["prompt_name"])
                if len(essays) >= limit:
                    return essays
        size = int(r.headers.get("Content-Length", 0))
        assert not size or r.raw.tell() == size, f"download stopped early: {r.raw.tell()} of {size} bytes"
    return essays


GRAMMAR = re.compile(r"\b(alot|dont|cant|wont|im|ive|thats|isnt|didnt|doesnt|i|(?:could|should|would|must) of|their (?:is|are)|"
                     r"(?:a|each|every|another) (?:students|teachers|drivers|persons|parents|childs)|effects? (?:a|the|their|your|our)|"
                     r"more (?:better|easier)|(?:he|she|it) (?:don't|have|are|were))\b| ,|,,|\.\.(?!\.)|[a-z][.,;][A-Za-z]{2}|(?<![.!?:\"”’)\n])\n")


GOOD_WORDS = set("texting driverless app apps etc mph smartphone smartphones extracurriculars impactful tech gps snapchat".split())


def collect_essay():
    rng = random.Random(f"{SEED}-essay")
    c = Collector("essay", "PERSUADE 2.0", "CC BY 4.0")
    essays, spell = read_persuade(), SpellChecker()
    c.rejects["_essays_read"] = len(essays)
    prompts = collections.Counter()
    cap = 180  # texts for one of the 15 prompts
    for level in ("6", "5"):  # the best essays first
        for key, (t, score, prompt) in shuffled(sorted((k, v) for k, v in essays.items() if v[1] == level), rng):
            if len(c.rows) >= GOAL["essay"]:
                break
            if prompts[prompt] >= cap:
                c.rejects["prompt_full"] += 1
                continue
            t = normalise(t)
            if re.search(r"generic_|_name|_school|_city|@\w|(?:PROPER|STUDENT|TEACHER|LOCATION|SCHOOL)_", t, re.I):
                c.rejects["placeholder"] += 1
                continue
            t = re.sub(r"(?<=[.!?\"”’'])\n+(?=\S)", "\n\n", t)
            cut = [x for x in pieces(t, rng) if n_words(x) >= 100]
            for k, x in enumerate(cut):
                words = set(re.findall(r"(?<![\w'’-])[a-z]{3,}(?![\w'’-])", x))
                if len(spell.unknown(words) - GOOD_WORDS) > n_words(x) / 250:
                    c.rejects["spelling"] += 1
                elif GRAMMAR.search(x):
                    c.rejects["typing_or_grammar"] += 1
                elif len(c.rows) < GOAL["essay"] and c.add(x, "persuade-" + key, f"{prompt} (score {score})", "before 2022", k):
                    prompts[prompt] += 1
    return c


# %% [markdown]
# ## email: EnronSent, business messages only, with personal details replaced (from notebook 01)

# %%
ENRON = "https://wstyler.ucsd.edu/files/enronsentv1.tar.gz"  # 25 MB, streamed into memory
BUSINESS = re.compile(r"\b(meeting|agreement|contract|report|review|schedul\w+|proposal|project|request\w*|customer|client|draft|budget|"
                      r"deadline|attached|conference|document\w*|discuss\w*|approv\w+|department|manager|application|position|interview|"
                      r"information|team|deal|issue|update|company|office|presentation|invoice|payment|resume|opportunit\w+)s?\b", re.I)
CLOSING = {"thanks", "thank you", "regards", "best regards", "kind regards", "warm regards", "best", "sincerely", "many thanks", "cheers",
           "yours truly", "best wishes", "respectfully", "thanks again", "thanks much", "love"}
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
    rng = random.Random(f"{SEED}-formal-email")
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
        if len(c.rows) >= GOAL["email"]:
            break
        t = normalise(unwrap([x.strip() for x in block]))
        if re.search(r"=20|=\n|=[0-9A-F]{2}", "\n".join(block)) or SENSITIVE.search(t):
            c.rejects["broken_or_sensitive"] += 1
            continue
        if not MIN_WORDS <= n_words(t) <= MAX_WORDS:
            c.rejects["length"] += 1
            continue
        if n_words(t) < 100 and sum(r["n_words"] < 100 for r in c.rows) >= 0.3 * GOAL["email"]:
            c.rejects["enough_short_ones"] += 1
            continue
        t = re.sub(r"(?<=[a-z,])\n+(?=[a-z(])", " ", t)  # a sentence broken by the mail client
        inner = [x.strip() for x in t.split("\n") if x.strip()][1:-1]
        if any(GREETING.match(x) and x.rstrip(" ,:!-").lower() not in CLOSING or re.match(r"[A-Z]{1,3}\.?$", x)
               or n_words(x) < 3 and x in names for x in inner):
            c.rejects["several_messages"] += 1
            continue
        if len(BUSINESS.findall(t)) < 2:
            c.rejects["not_business"] += 1
            continue
        c.add(anonymise(t, names, rng), f"{name}:{line}", name, "before 2004")
    return c


# %% [markdown]
# ## Run everything, check it, save it

# %%
COLLECT = dict(proposal=collect_proposal, essay=collect_essay, email=collect_email)


def main(styles=tuple(COLLECT)):
    with ThreadPoolExecutor(len(styles)) as ex:
        done = dict(zip(styles, ex.map(lambda s: COLLECT[s](), styles)))
    rows, report = [], {}
    for s, c in done.items():
        for i, r in enumerate(c.rows):
            r["id"] = f"{s}-f{i:04d}"
        rows += c.rows
        w = [r["n_words"] for r in c.rows] or [0]
        report[s] = dict(kept=len(c.rows), documents=len({r["doc_id"] for r in c.rows}),
                         words=dict(min=min(w), median=statistics.median(w), max=max(w)),
                         sources=dict(collections.Counter(r["source"] for r in c.rows)),
                         sub_sources=dict(collections.Counter(r["sub_source"] for r in c.rows).most_common(20)),
                         rejected=dict(c.rejects))
    with open(f"{OUT}/formal_human_texts.jsonl", "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(f"{OUT}/formal_report.json", "w", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    short = {s: len(c.rows) for s, c in done.items() if len(c.rows) < NEED[s]}
    assert not short or os.environ.get("ESSAY_LIMIT"), f"not enough texts: {short}"
    assert len({(r["doc_id"], r["part"]) for r in rows}) == len(rows), "duplicate documents"
    for r in rows:
        left = [x for x in EMAIL.findall(r["human_text"]) if x != "name@example.com"]
        left += [x for x in PHONE.findall(r["human_text"]) if "555-01" not in x]
        assert not left, f"contact details left in {r['id']}"
    print(f"OK: {len(rows)} texts saved")
    return rows


if __name__ == "__main__":
    ROWS = main(tuple(os.environ["STYLES"].split(",")) if os.environ.get("STYLES") else tuple(COLLECT))
