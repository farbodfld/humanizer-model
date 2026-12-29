"""Make a blind reading page: 30 pairs, the reader picks the more natural version.

Usage: python scripts/make_blind_test.py data/pilot/evaluate
In 20 pairs the model output stands next to the AI input, in 10 pairs next to the real human text.
The key is written to a separate file, so the page itself does not reveal anything. Standard library only.
"""
import html
import json
import pathlib
import random
import re
import sys

ADULT = re.compile(r"\b(cock|aroused?|arousal|fuck\w*|motherfucker|shit|tranny|trannies|naked|sex\w*)\b", re.I)
PAGE = """<!DOCTYPE html>
<html lang="fa" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>مقایسه‌ی متن‌ها</title><style>
:root { color-scheme: light dark; --bg:#f6f5f2; --card:#fff; --ink:#22242a; --soft:#666a73; --line:#d9d7d0; --pick:#1f6f5c; }
@media (prefers-color-scheme: dark) { :root { --bg:#17191d; --card:#20232a; --ink:#e8e8e6; --soft:#a2a6ae; --line:#383c45; --pick:#58b89f; } }
* { box-sizing:border-box } body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.8 Tahoma, "Segoe UI", sans-serif }
main { max-width:1080px; margin:auto; padding:24px 16px 110px } h1 { font-size:22px; margin:0 0 8px } h2 { font-size:16px; margin:0 0 10px }
section { border-top:1px solid var(--line); padding:22px 0 } .two { display:grid; grid-template-columns:1fr 1fr; gap:14px; direction:ltr }
.text { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px 16px; direction:ltr; text-align:left;
  font:16px/1.65 Georgia, serif; white-space:pre-wrap; overflow-wrap:anywhere } .text b { display:block; font:700 14px Tahoma; color:var(--soft) }
.pick { display:flex; gap:8px; margin-top:12px; flex-wrap:wrap; justify-content:center; direction:ltr }
button { direction:rtl; font:15px Tahoma, sans-serif; padding:9px 18px; border:1px solid var(--line); border-radius:8px; background:var(--card); color:var(--ink); cursor:pointer }
button[aria-pressed=true], #copy { background:var(--pick); border-color:var(--pick); color:var(--bg) } button:focus-visible { outline:3px solid var(--pick); outline-offset:2px }
footer { position:fixed; inset:auto 0 0 0; background:var(--card); border-top:1px solid var(--line); padding:12px 16px; display:flex; gap:16px; justify-content:center; align-items:center; flex-wrap:wrap }
textarea { width:100%; height:70px; direction:ltr } @media (max-width:720px) { .two { grid-template-columns:1fr } }
</style></head><body><main>
<h1>کدام نسخه طبیعی‌تر است؟</h1>
<p>هر بار دو نسخه از یک متن را می‌بینی. نسخه‌ای را انتخاب کن که بیشتر شبیه نوشته‌ی یک آدم واقعی است. غلط املایی یا لحن خودمانی لزوماً بد نیست. جواب‌ها روی همین کامپیوتر ذخیره می‌شوند و می‌توانی وسط کار صفحه را ببندی و بعد ادامه بدهی.</p>
__ITEMS__
<section id="end" hidden><h2>متن جواب‌ها (این را در چت بفرست)</h2><textarea id="out" readonly aria-label="متن جواب‌ها"></textarea></section>
</main><footer><span id="count" role="status"></span><button id="copy">کپی جواب‌ها</button></footer>
<script>
const KEY = "blind-__ID__", total = __TOTAL__;
let picks = {}; try { picks = JSON.parse(localStorage.getItem(KEY)) || {} } catch (e) {}
const result = () => Object.keys(picks).map(Number).sort((a, b) => a - b).map(n => n + picks[n]).join(" ");
function draw() {
  document.querySelectorAll("button[data-n]").forEach(b => b.setAttribute("aria-pressed", picks[b.dataset.n] === b.dataset.v));
  document.getElementById("count").textContent = Object.keys(picks).length + " از " + total + " جواب داده شده";
}
document.querySelectorAll("button[data-n]").forEach(b => b.onclick = () => {
  picks[b.dataset.n] = b.dataset.v; try { localStorage.setItem(KEY, JSON.stringify(picks)) } catch (e) {} draw();
});
document.getElementById("copy").onclick = async e => {
  const out = document.getElementById("out"); out.value = result(); document.getElementById("end").hidden = false;
  let ok = true; try { await navigator.clipboard.writeText(out.value) } catch (err) { out.select(); ok = document.execCommand("copy") }
  e.target.textContent = ok ? "کپی شد" : "از کادر بالا کپی کن"; setTimeout(() => e.target.textContent = "کپی جواب‌ها", 2500);
};
draw();
</script></body></html>"""


def main(folder):
    folder = pathlib.Path(folder)
    rng, pairs = random.Random(29), []
    rows = [json.loads(x) for x in open(folder / "checked_outputs.jsonl", encoding="utf8")]
    for style in sorted({r["style"] for r in rows}):
        pool = []
        for r in rows:
            model = next((o["text"] for o in r["outputs"] if not o["problems"]), None)
            if r["style"] == style and model and 35 <= len(r["human_text"].split()) <= 170 \
                    and not any(ADULT.search(t) for t in (model, r["ai_text"], r["human_text"])):
                pool.append((r, model))
        pairs += rng.sample(pool, 5)
    # (what stands next to the model output, is the model output on the left), exactly half on each side
    against = [("ai", i % 2 == 0) for i in range(20)] + [("human", i % 2 == 0) for i in range(10)]
    rng.shuffle(against)
    order = list(zip(pairs, against))
    rng.shuffle(order)
    items, key = [], []
    for n, ((r, model), (other, model_left)) in enumerate(order, 1):
        both = [("model", model), (other, r["ai_text"] if other == "ai" else r["human_text"])]
        if not model_left:
            both.reverse()
        key.append(dict(n=n, id=r["id"], style=r["style"], A=both[0][0], B=both[1][0]))
        texts = "".join(f'<div class="text"><b>{x}</b>{html.escape(t[1].strip())}</div>' for x, t in zip("AB", both))
        buttons = "".join(f'<button data-n="{n}" data-v="{v}" aria-pressed="false">{label}</button>'
                          for v, label in (("A", "A طبیعی‌تر است"), ("=", "فرقی ندارد"), ("B", "B طبیعی‌تر است")))
        items.append(f'<section><h2>متن {n} از {len(order)}</h2><div class="two">{texts}</div><div class="pick">{buttons}</div></section>')
    page = PAGE.replace("__TOTAL__", str(len(order))).replace("__ID__", folder.parent.name).replace("__ITEMS__", "\n".join(items))
    (folder / "blind_test.html").write_text(page, encoding="utf8")
    (folder / "blind_key.json").write_text(json.dumps(key, indent=1), encoding="utf8")
    print(len(order), "pairs,", sum(len(re.findall(r"\S+", m)) * 2 for (_, m), _ in order), "words to read (about)")


if __name__ == "__main__":
    main(sys.argv[1])
