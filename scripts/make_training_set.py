"""Join the pilot pairs, the formal pairs and the humanizer pairs into one training set with a clean split.

Usage: python scripts/make_training_set.py [folder of the pair notebook output] [output folder]
Output: train, humanizer_train, validation, test, humanizer_test (jsonl) and split_report.json. Nothing is uploaded.

Rules
- The parts of the pilot and of the humanizer pairs do not change. New documents get their part here.
- Documents that share 12 words in a row stay together. A document that is close to a held-out text is not used.
- Pairs that share more than 60% of their words in order teach copying, so they are not in the training part.
- A pair that shares more than about 20 words in a row with the private test set stops the script.
"""
import collections
import json
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).parents[1] / "data"
SEED = 20221130
LIMITS = {"Ministral-3-8B-Instruct": 0.82}  # from the pilot, to be checked again by reading the formal pairs
DEFAULT_LIMIT = 0.75
MAX_OVERLAP = 0.6
HELD_OUT = 40        # pairs of each formal style in validation, and the same number in test
MAX_GROUP = 5        # larger groups of linked documents always go to training
SAME_TAG = {"application": "essay"}  # too few personal statements for a tag of their own
WINDOW = 12
PRIVATE_LIMIT = 8  # shared 12-word sequences, enough for a stock closing line but not for a real text


def read(path):
    return [json.loads(x) for x in open(path, encoding="utf8")]


def write(path, rows):
    with open(path, "w", encoding="utf8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def windows(text):
    w = re.findall(r"\w+", text.lower())
    return {hash(tuple(w[i:i + WINDOW])) for i in range(len(w) - WINDOW + 1)}


def judged_bad(path):
    """Humanizer pairs where both models found a changed meaning, a lost point or an added claim."""
    votes = collections.defaultdict(dict)
    for r in read(path):
        votes[r["pair_id"]][r["generator"]] = bool(re.search(r"^\W*(CHANGED|LOST|ADDED)\b", r["ai_text"] or "", re.M))
    return {p for p, v in votes.items() if len(v) == 2 and all(v.values())}


def groups_of(rows):
    """Give each document the name of its group. Documents with a shared 12-word sequence are in one group."""
    parent = {r["doc_id"]: r["doc_id"] for r in rows}

    def root(d):
        while parent[d] != d:
            parent[d] = parent[parent[d]]
            d = parent[d]
        return d
    first = {}
    for r in rows:
        for w in windows(r["human_text"]) | windows(r["ai_text"]):
            parent[root(r["doc_id"])] = root(first.setdefault(w, r["doc_id"]))
    names = {}
    for d in sorted(parent):  # the first document gives the name, so the split is the same in every run
        names.setdefault(root(d), d)
    return {d: names[root(d)] for d in parent}


def split(pilot, formal, humanizer):
    """Return the five parts and the number of rows that were left out, by reason."""
    group = groups_of([r for rows in (*pilot.values(), formal, *humanizer.values()) for r in rows])
    held = {group[r["doc_id"]] for r in pilot["validation"] + pilot["test"] + humanizer["test"]}
    fixed = {group[r["doc_id"]] for rows in (*pilot.values(), *humanizer.values()) for r in rows}
    lost = collections.Counter()

    def keep(rows, name):
        out = [r for r in rows if group[r["doc_id"]] not in held]
        lost[f"{name}_close_to_held_out"] += len(rows) - len(out)
        return out
    train, extra, formal = keep(pilot["train"], "pilot"), keep(humanizer["train"], "humanizer"), keep(formal, "formal")
    parts = dict(validation=list(pilot["validation"]), test=list(pilot["test"]))
    members = collections.defaultdict(list)
    for r in formal:
        members[group[r["doc_id"]]].append(r)
    rng, free = random.Random(SEED), collections.defaultdict(list)
    for g in sorted(members):
        if g in fixed or len(members[g]) > MAX_GROUP or len({r["style"] for r in members[g]}) > 1:
            train += members[g]
        else:
            free[members[g][0]["style"]].append(g)
    for style in sorted(free):
        rng.shuffle(free[style])
        count = collections.Counter()
        for g in free[style]:
            part = next((p for p in ("test", "validation") if count[p] < HELD_OUT), None)
            (parts[part] if part else train).extend(members[g])
            count[part] += len(members[g])
    out = [r for r in train if r["overlap"] <= MAX_OVERLAP]
    lost["train_too_similar"] = len(train) - len(out)
    parts = dict(train=out, humanizer_train=extra, **parts, humanizer_test=list(humanizer["test"]))
    for rows in parts.values():
        rng.shuffle(rows)
    return parts, lost


def check(parts, private):
    """Stop if a training text is close to a held-out text or to a private test text."""
    def all_windows(names):
        return set().union(*(windows(r["human_text"]) | windows(r["ai_text"]) for n in names for r in parts[n]))
    train = all_windows(("train", "humanizer_train"))
    held = all_windows(("validation", "test", "humanizer_test"))
    secret = set().union(*(windows(t) for t in private))
    assert not train & held, "training and held-out texts share a 12-word sequence"
    pairs = [r for rows in parts.values() for r in rows]
    shared = {r["id"]: len((windows(r["human_text"]) | windows(r["ai_text"])) & secret) for r in pairs}
    print("pairs with a stock phrase that is also in the private test set:", {k: n for k, n in shared.items() if n})
    assert max(shared.values()) <= PRIVATE_LIMIT, "a text of the private test set is in the data"
    ids = [r["id"] for r in pairs]
    assert len(ids) == len(set(ids)), "a pair is used twice"


def main(pairs_dir, out_dir):
    pairs_dir, out_dir = pathlib.Path(pairs_dir), pathlib.Path(out_dir)
    pilot = {p: read(ROOT / f"pilot/split/{p}.jsonl") for p in ("train", "validation", "test")}
    raw = read(pairs_dir / "formal_pairs.jsonl")
    dropped = pairs_dir / "drop_ids.txt"  # pairs rejected by reading, one id per line
    by_hand = set(dropped.read_text(encoding="utf8").split()) if dropped.exists() else set()
    formal = [r for r in raw if r["similarity"] >= LIMITS.get(r["generator"], DEFAULT_LIMIT) and r["id"] not in by_hand]
    bad = judged_bad(pairs_dir / "judged_humanizer_pairs.jsonl") | by_hand
    humanizer, removed = {}, 0
    for p in ("train", "test"):
        rows = read(ROOT / f"humanizer_pairs/{p}.jsonl")
        humanizer[p] = [dict(r, style=SAME_TAG.get(r["style"], r["style"])) for r in rows if r["id"] not in bad]
        removed += len(rows) - len(humanizer[p])
    parts, lost = split(pilot, formal, humanizer)
    check(parts, [r[k] for r in read(ROOT / "own_test/own_test_set.jsonl") for k in ("ai_text", "solvely_raw") if r[k]])

    lost.update(formal_low_similarity_or_by_hand=len(raw) - len(formal), humanizer_changed_meaning=removed)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(left_out=dict(lost))
    for name, rows in parts.items():
        write(out_dir / f"{name}.jsonl", rows)
        report[name] = dict(pairs=len(rows), styles=dict(collections.Counter(r["style"] for r in rows)),
                            generators=dict(collections.Counter(r["generator"] for r in rows)),
                            words=sum(len((r["ai_text"] + " " + r["human_text"]).split()) for r in rows))
    (out_dir / "split_report.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:] + [ROOT / "formal/pairs", ROOT / "training"][len(sys.argv) - 1:]))
