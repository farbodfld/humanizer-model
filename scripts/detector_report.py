"""Compare detector scores of the AI input, the model output and the real human text.

Usage: python scripts/detector_report.py data/pilot/evaluate
Needs checked_outputs.jsonl (from check_outputs.py) and detector_scores.jsonl in that folder. Standard library only.

"picked" is the first candidate that passes the fact checks. If none passes, the AI input is returned unchanged, as the app would do.
"""
import json
import pathlib
import random
import statistics
import sys

# sign: after multiplying, a HIGH value always means AI. limit: the published limit, None if there is none
DETECTORS = {"binoculars": (-1, 0.9015310749276843), "fast_detect_falcon": (1, None), "fast_detect_neo": (1, None)}


def auroc(ai, human):
    """Chance that a random AI text gets a higher AI score than a random human text. 0.5 means the detector cannot tell."""
    return sum((a > h) + 0.5 * (a == h) for a in ai for h in human) / (len(ai) * len(human))


def main(folder):
    folder = pathlib.Path(folder)
    rows = [json.loads(x) for x in open(folder / "checked_outputs.jsonl", encoding="utf8")]
    score = {}
    for x in open(folder / "detector_scores.jsonl"):
        d = json.loads(x)
        score[d["id"], d["text"]] = d
    for r in rows:
        r["picked"] = next((str(i) for i, o in enumerate(r["outputs"]) if not o["problems"]), "ai")
    report = dict(texts=len(rows), source_returned=sum(r["picked"] == "ai" for r in rows))
    for name, (sign, limit) in DETECTORS.items():
        def values(which, part=rows):
            return [sign * score[r["id"], r["picked"] if which == "picked" else which][name] for r in part]
        human = values("human")
        strict = sorted(human)[int(len(human) * 0.95)]  # 5% of our real human texts are above this
        out = report[name] = {}
        for which in ("ai", "0", "picked", "human"):
            v, label = values(which), {"0": "first_candidate"}.get(which, which)
            out[label] = dict(median=round(sign * statistics.median(v), 3), auroc_against_human=round(auroc(v, human), 3),
                              flagged_at_5_percent_false_alarms=round(100 * sum(x > strict for x in v) / len(v), 1))
            if limit:
                out[label]["flagged_at_published_limit"] = round(100 * sum(x > sign * limit for x in v) / len(v), 1)
        rng, diffs = random.Random(1), []
        for _ in range(300):  # how sure is the drop, texts drawn again with replacement
            part = [rng.choice(rows) for _ in rows]
            h = values("human", part)
            diffs.append(auroc(values("ai", part), h) - auroc(values("picked", part), h))
        diffs.sort()
        out["auroc_drop_95_percent_interval"] = [round(diffs[7], 3), round(diffs[292], 3)]
        out["auroc_by_style"] = {}
        for s in sorted({r["style"] for r in rows}):
            part = [r for r in rows if r["style"] == s]
            h = values("human", part)
            out["auroc_by_style"][s] = [round(auroc(values(w, part), h), 2) for w in ("ai", "picked")]
    (folder / "detector_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
