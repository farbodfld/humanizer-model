"""Turn a `# %%` Python file into a Jupyter notebook next to it.

Usage: python scripts/build_notebook.py kaggle/01_pilot_human_texts/pilot_human_texts.py
"""
import json
import pathlib
import re
import sys

src = pathlib.Path(sys.argv[1])
cells = []
for part in re.split(r"^# %%", src.read_text(encoding="utf8"), flags=re.M)[1:]:
    head, _, body = part.partition("\n")
    body = body.strip("\n")
    kind = "markdown" if "[markdown]" in head else "code"
    if kind == "markdown":
        body = re.sub(r"^# ?", "", body, flags=re.M)
    cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{len(cells):02d}", "source": body.splitlines(keepends=True)}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    cells.append(cell)
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = src.with_suffix(".ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
print(f"wrote {out} ({len(cells)} cells)")
