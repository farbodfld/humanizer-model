# %% [markdown]
# # Phase 0: check that the GPU is visible and the imports work

# %%
import importlib.metadata as md
import shutil

import torch

print("torch", torch.__version__, "cuda", torch.version.cuda)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GB")
for name in ("transformers", "accelerate", "bitsandbytes", "peft", "trl", "datasets", "spacy"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "not installed")
for path in ("/kaggle/working", "/tmp"):
    print(path, f"{shutil.disk_usage(path).free / 1e9:.0f} GB free")

assert torch.cuda.is_available(), "no GPU visible"
x = torch.randn(2000, 2000, device="cuda", dtype=torch.float16)
print("fp16 matmul ok:", bool(torch.isfinite(x @ x).all()))
