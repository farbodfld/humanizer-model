"""Select the best commercial humanizer outputs from HumanizerBench as training pairs.

Input: the LLM text. Target: the humanizer output. A pair is kept only if
- the tool's terms allow it (ALLOWED below, reasons in DATA_SOURCES.md),
- GPTZero rates the output as human,
- numbers, names, links and placeholders are the same on both sides,
- the meaning score is high and the length is similar.
Train and test share no topic: source texts about the same thing always go to the same side.

Usage: python scripts/select_humanizer_pairs.py   (needs spacy and en_core_web_sm)
"""
import collections, difflib, json, os, random, re, statistics, sys

sys.path.insert(0, "kaggle/03_build_pairs")
os.environ.setdefault("OUT_DIR", ".")
import build_pairs as b

SRC, OUT = "data/sources/humanizerbench/", "data/humanizer_pairs/"
ALLOWED = {"writehuman", "stealth-writer", "hix-bypass", "rephrasy", "humbot", "ryne", "unaimytext"}
UNREAD = {"humanize-ai-pro", "ai-humanize-io", "walter-writes", "supwriter", "stealthbypass"}  # terms could not be read
STYLE = dict(blog_post="blog", marketing_copy="web", discussion_board="opinion", news_article="news", business_email="email",
             application_essay="application", academic_essay="academic")
MIN_HUMAN, MIN_MEANING, LENGTH = 0.5, 0.85, (0.7, 1.4)
SAME_TOPIC = 0.22   # shared long words between two source texts
TEST_SHARE = 0.2


def load(name):
    return [json.loads(x) for x in open(f"{SRC}{name}.jsonl", encoding="utf8")]


def topics(samples):
    """Group source texts that share a topic, also through a third text."""
    bag = {s["id"]: set(re.findall(r"\w{4,}", s["input_text"].lower())) for s in samples}
    parent = {i: i for i in bag}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    ids = sorted(bag)
    for n, i in enumerate(ids):
        for j in ids[:n]:
            if len(bag[i] & bag[j]) / len(bag[i] | bag[j]) > SAME_TOPIC:
                parent[root(i)] = root(j)
    return {i: root(i) for i in ids}


def problem(ai, out, meaning, nlp):
    if meaning < MIN_MEANING:
        return "meaning"
    if not LENGTH[0] <= len(out.split()) / len(ai.split()) <= LENGTH[1]:
        return "length"
    if b.numbers(ai) != b.numbers(out):
        return "numbers"
    if b.urls(ai) != b.urls(out):
        return "links"
    if {x.lower() for x in b.PLACEHOLDER.findall(ai)} != {x.lower() for x in b.PLACEHOLDER.findall(out)}:
        return "placeholders"
    if re.search(r"[\u200b-\u200f\u2060\ufeff\u0400-\u04ff\u0370-\u03ff]", out) and not re.search(r"[\u0370-\u04ff]", ai):
        return "hidden_or_lookalike_letters"
    if b.missing(b.names(ai, nlp), out) or b.missing(b.names(out, nlp), ai):
        return "names"
    return None


def main():
    samples = {s["id"]: s for s in load("samples")}
    topic = topics(samples.values())
    score = collections.defaultdict(dict)
    for d in load("detector_scores"):
        score[d["cycle"], d["test_id"]][d["detector_slug"]] = d["raw_score"]
    nlp, rows, lost, waiting = b.load_nlp(), [], collections.Counter(), collections.Counter()
    for t in load("tests"):
        tool = t["humanizer_slug"]
        if t["status"] != "complete" or not t["output_text"]:
            continue
        if tool not in ALLOWED | UNREAD:
            lost["terms"] += 1
            continue
        s = score[t["cycle"], t["id"]]
        ai, out = b.clean(t["input_text"]), b.clean(t["output_text"])
        why = "gptzero_ai" if (s.get("gptzero") or 0) < MIN_HUMAN else problem(ai, out, t["meaning_preservation"] or 0, nlp)
        if tool in UNREAD:
            waiting["good" if not why else "bad"] += 1
            continue
        if why:
            lost[why] += 1
            continue
        rows.append(dict(id="hb-" + t["id"], doc_id=t["sample_id"], topic=topic[t["sample_id"]],
                         style=STYLE[samples[t["sample_id"]]["category"]], kind=samples[t["sample_id"]]["prompt_slug"],
                         ai_text=ai, human_text=out, source="HumanizerBench", generator=samples[t["sample_id"]]["source_model_slug"],
                         humanizer=tool, meaning=t["meaning_preservation"], gptzero=s["gptzero"], pangram=s.get("pangram"),
                         overlap=round(difflib.SequenceMatcher(None, ai.split(), out.split(), autojunk=False).ratio(), 3)))
    # whole topics go to the test side, kind by kind, until each kind has its share
    rng, test = random.Random(b.SEED), set()
    for kind in sorted({r["kind"] for r in rows}):
        mine = [r for r in rows if r["kind"] == kind]
        groups = sorted({r["topic"] for r in mine})
        rng.shuffle(groups)
        for g in groups:
            if g not in test and sum(r["topic"] in test | {g} for r in rows) <= TEST_SHARE * len(rows) and \
                    sum(r["topic"] in test | {g} for r in mine) <= max(1, 1.2 * TEST_SHARE * len(mine)):
                test.add(g)
    os.makedirs(OUT, exist_ok=True)
    report = dict(kept=len(rows), lost=dict(lost.most_common()), waiting_for_terms=dict(waiting))
    for name, part in (("train", [r for r in rows if r["topic"] not in test]), ("test", [r for r in rows if r["topic"] in test])):
        with open(f"{OUT}{name}.jsonl", "w", encoding="utf8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
        report[name] = dict(pairs=len(part), source_texts=len({r["doc_id"] for r in part}), topics=len({r["topic"] for r in part}),
                            kind=dict(collections.Counter(r["kind"] for r in part)),
                            tool=dict(collections.Counter(r["humanizer"] for r in part)),
                            words_median=statistics.median(len(r["ai_text"].split()) for r in part),
                            overlap_median=statistics.median(r["overlap"] for r in part),
                            pangram=dict(human=sum((r["pangram"] or 0) >= 0.5 for r in part),
                                         ai=sum(r["pangram"] is not None and r["pangram"] < 0.5 for r in part),
                                         no_score=sum(r["pangram"] is None for r in part)))
    json.dump(report, open(OUT + "report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
