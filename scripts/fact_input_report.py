"""Compare the new training input (written from a fact list) with the old rewrite and the human text.

Usage: python scripts/fact_input_report.py data/pilot/fact_input
Needs spacy with en_core_web_sm. Uses the same checks as the pair filter. Writes checked_versions.jsonl and check_report.json.
"""
import collections
import json
import os
import pathlib
import statistics
import sys
import tempfile

os.environ.setdefault("OUT_DIR", tempfile.mkdtemp())
os.environ.setdefault("MODEL_TMP", os.environ["OUT_DIR"])
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "kaggle/03_build_pairs"))
import build_pairs as b  # noqa: E402
from detector_report import DETECTORS, auroc  # noqa: E402


def main(folder):
    folder, nlp = pathlib.Path(folder), b.load_nlp()
    rows = [json.loads(x) for x in open(folder / "fact_input_texts.jsonl", encoding="utf8")]
    score = {}
    for x in open(folder / "detector_scores.jsonl"):
        d = json.loads(x)
        score[d["id"], d["text"]] = d
    for r in rows:
        for v in r["versions"]:
            v["problems"] = b.check(r["human_text"], v["text"], nlp)
            v["overlap"] = round(b.overlap(r["human_text"], v["text"]), 2)
        r["old_overlap"] = round(b.overlap(r["human_text"], r["old_ai_text"]), 2)
    every, n = [v for r in rows for v in r["versions"]], len(rows)
    report = dict(texts=n, versions=len(every),
                  problems=dict(collections.Counter(p for v in every for p in v["problems"]).most_common()),
                  versions_ok=sum(not v["problems"] for v in every),
                  texts_with_an_ok_version=sum(any(not v["problems"] for v in r["versions"]) for r in rows),
                  median_similarity=dict(old=statistics.median(r["old_similarity"] for r in rows),
                                         new=statistics.median(v["similarity"] for v in every)),
                  median_overlap=dict(old=statistics.median(r["old_overlap"] for r in rows),
                                      new=statistics.median(v["overlap"] for v in every)))
    for key in ("generator", "style"):
        report["ok_by_" + key] = {k: f"{sum(not v['problems'] for r in rows if r[key] == k for v in r['versions'])}"
                                     f"/{2 * sum(r[key] == k for r in rows)}" for k in sorted({r[key] for r in rows})}
    good = [(r["id"], str(i)) for r in rows for i, v in enumerate(r["versions"]) if not v["problems"]]
    for name, (sign, _) in DETECTORS.items():
        human = [sign * score[r["id"], "human"][name] for r in rows]
        report[name + "_auroc"] = dict(
            old=round(auroc([sign * score[r["id"], "old"][name] for r in rows], human), 3),
            new=round(auroc([sign * score[r["id"], k][name] for r in rows for k in "01"], human), 3),
            new_ok_only=round(auroc([sign * score[k][name] for k in good], human), 3))
    (folder / "checked_versions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    (folder / "check_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
