"""Count changed facts in the model outputs, compared with the AI input text.

Usage: python scripts/check_outputs.py data/pilot/train_8b/validation_outputs.jsonl
Needs spacy with en_core_web_sm. Uses the same checks as the pair filter.
"""
import collections
import json
import os
import pathlib
import sys
import tempfile

os.environ.setdefault("OUT_DIR", tempfile.mkdtemp())
os.environ.setdefault("MODEL_TMP", os.environ["OUT_DIR"])
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "kaggle/03_build_pairs"))
import build_pairs as b  # noqa: E402

KINDS = ["numbers", "name_lost", "name_added", "quotes", "urls", "length", "extra_text", "almost_identical"]


def problems(source, out, nlp):
    # words that both texts must share, extra headings such as "### Summary", and outputs that never ended
    bad = [k for k in b.check(source, out["text"], nlp) if k in KINDS] if out["text"] else ["length"]
    if "###" in out["text"] or not out["stopped"]:
        bad.append("extra_text")
    return bad


def main(path):
    rows, nlp = [json.loads(x) for x in open(path, encoding="utf8")], b.load_nlp()
    for r in rows:
        for o in r["outputs"]:
            o["problems"] = problems(r["ai_text"], o, nlp)
    n = len(rows)
    first = [r["outputs"][0]["problems"] for r in rows]
    count = collections.Counter(k for p in first for k in p)
    report = dict(texts=n, first_candidate={k: count[k] for k in KINDS},
                  first_candidate_ok=sum(not p for p in first),
                  numbers_kept_percent=round(100 * (1 - count["numbers"] / n), 1),
                  names_kept_percent=round(100 * (1 - sum("name_lost" in p or "name_added" in p for p in first) / n), 1),
                  any_candidate_ok=sum(any(not o["problems"] for o in r["outputs"]) for r in rows),
                  ok_by_style={s: f"{sum(not r['outputs'][0]['problems'] for r in rows if r['style'] == s)}"
                                  f"/{sum(r['style'] == s for r in rows)}" for s in sorted({r["style"] for r in rows})})
    out = pathlib.Path(path)
    out.with_name("checked_outputs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    out.with_name("check_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
