"""Merge a LoRA adapter into its base model on CPU and save the full model, so evaluation loads a plain model:

    CUDA_VISIBLE_DEVICES= python -m rlplan.merge --adapter runs/generalist/final --out merged/generalist
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from peft import PeftModel
from transformers import AutoTokenizer

from .train import load_model

# Copied as-is from a local base-model dir (the HF-only Ministral 3 view): re-saving Ministral's tokenizer through
# transformers gives a dir that fails to load again.
LOCAL_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
               "SYSTEM_PROMPT.txt", "processor_config.json", "preprocessor_config.json")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None,
                   help="default: the adapter's base_model_name_or_path (for Ministral adapters downloaded from the "
                        "Hub, pass the local HF-only view from scripts/hf_only_copy.py so its tokenizer files are "
                        "copied as-is)")
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    args.model = args.model or json.loads((Path(args.adapter) / "adapter_config.json").read_text())["base_model_name_or_path"]

    model = load_model(args.model)
    model = PeftModel.from_pretrained(model, args.adapter, torch_device="cpu").merge_and_unload()
    model.save_pretrained(args.out)
    if Path(args.model).is_dir():
        for name in LOCAL_FILES:
            if (Path(args.model) / name).exists():
                shutil.copy(Path(args.model) / name, Path(args.out) / name)
    else:
        AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
        # vLLM builds the multimodal processor for Gemma 4 even for text-only prompts: copy the base processor config.
        for name in ("processor_config.json", "preprocessor_config.json"):
            try:
                shutil.copy(hf_hub_download(args.model, name), Path(args.out) / name)
            except EntryNotFoundError:
                pass
    print(f"merged {args.adapter} into {args.model} -> {args.out}")


if __name__ == "__main__":
    main()
