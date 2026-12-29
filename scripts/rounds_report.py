"""Detector scores and fact checks after each rewriting round.

Usage: python scripts/rounds_report.py data/pilot/three_rounds
Needs rounds.jsonl and detector_scores.jsonl from kernel 09. Standard library only.
"""
import json
import pathlib
import random
import statistics
import sys

from detector_report import DETECTORS, auroc

TEXTS = ("ai", "1", "2", "3")


def main(folder):
    folder = pathlib.Path(folder)
    rows = [json.loads(x) for x in open(folder / "rounds.jsonl", encoding="utf8")]
    score = {}
    for x in open(folder / "detector_scores.jsonl"):
        d = json.loads(x)
        assert (d["id"], d["text"]) not in score
        score[d["id"], d["text"]] = d
    report = dict(texts=len(rows), rounds={}, detectors={})
    for i in range(3):
        part = [r["rounds"][i] for r in rows]
        report["rounds"][i + 1] = dict(
            first_candidate_ok=sum(not p["candidates"][0]["problems"] for p in part),
            changed=sum(p["changed"] for p in part),
            median_similarity=round(statistics.median(p["similarity"] for p in part), 3),
            lowest_similarity=round(min(p["similarity"] for p in part), 3),
            median_length_ratio=round(statistics.median(len(p["text"].split()) / len(r["ai_text"].split()) for p, r in zip(part, rows)), 3))
    for name, (sign, limit) in DETECTORS.items():
        def values(which, part=rows):
            return [sign * score[r["id"], which][name] for r in part]
        human = values("human")
        out = report["detectors"][name] = {}
        for which in TEXTS + ("human",):
            v = values(which)
            out[which] = dict(median=round(sign * statistics.median(v), 3), auroc=round(auroc(v, human), 3))
            if limit:
                out[which]["flagged_percent"] = round(100 * sum(x > sign * limit for x in v) / len(v), 1)
        for a, b in (("ai", "3"), ("1", "3")):
            rng, diffs = random.Random(1), []
            for _ in range(300):  # texts drawn again with replacement
                part = [rng.choice(rows) for _ in rows]
                h = values("human", part)
                diffs.append(auroc(values(a, part), h) - auroc(values(b, part), h))
            diffs.sort()
            out[f"drop_{a}_to_{b}_95_percent_interval"] = [round(diffs[7], 3), round(diffs[292], 3)]
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1])
