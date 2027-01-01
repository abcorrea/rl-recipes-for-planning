"""Make an HF-format-only view of a Hugging Face model repo (symlinks into the HF cache).

vLLM loads a repo that also ships Mistral-native files (consolidated*.safetensors, params.json, tekken.json) in
Mistral's own format and tokenizer, but TRL syncs the trained weights into vLLM under HF parameter names. Pointing
--model at this view makes vLLM, TRL and transformers all use the HF config, weights and tokenizer.

    python scripts/hf_only_copy.py mistralai/Ministral-3-3B-Reasoning-2512 models/Ministral-3-3B-Reasoning-2512-hf \
        e050096d628a3d9f2bd6ee4123ffe09c252edfab   # optional revision (the one our runs used)
"""

import os
import sys

from huggingface_hub import snapshot_download

NATIVE = ["consolidated*", "params.json", "tekken.json"]

repo, dst = sys.argv[1], sys.argv[2]
src = snapshot_download(repo, revision=sys.argv[3] if len(sys.argv) > 3 else None, ignore_patterns=NATIVE)
os.makedirs(dst, exist_ok=True)
for f in sorted(os.listdir(src)):
    # snapshot_download's ignore_patterns only limits the download: a cache that already holds the full snapshot
    # still lists the native files, so skip them here too.
    if f.startswith("consolidated") or f in ("params.json", "tekken.json"):
        continue
    link = os.path.join(dst, f)
    if not os.path.lexists(link):
        os.symlink(os.path.realpath(os.path.join(src, f)), link)
print(dst, sorted(os.listdir(dst)))
