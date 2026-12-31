"""Make the folder that is dragged into Google Drive to run notebook 13 on free Colab.

Usage: python scripts/make_colab_folder.py
Writes data/colab_upload/humanizer_13 (git-ignored): the notebook, set to a T4 GPU, and its two input files.
"""
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data/colab_upload/humanizer_13"
OUT.mkdir(parents=True, exist_ok=True)

nb = json.loads((ROOT / "kaggle/13_build_formal_pairs/build_formal_pairs.ipynb").read_text(encoding="utf8"))
nb["metadata"] |= {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}
(OUT / "build_formal_pairs.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf8", newline="\n")
shutil.copy(ROOT / "data/formal/formal_human_texts.jsonl", OUT)
shutil.copy(ROOT / "data/humanizer_pairs/kaggle_upload/humanizer_pairs.jsonl", OUT)
for f in sorted(OUT.iterdir()):
    print(f"{f.stat().st_size / 1e6:6.1f} MB  {f.name}")
