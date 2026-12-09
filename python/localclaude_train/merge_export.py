"""Merges a LoRA adapter into its base model and saves standalone safetensors weights (fp16 by default) plus the
tokenizer — the input for `ollama create` (safetensors import) or llama.cpp's convert_hf_to_gguf.py.
Without --adapter it re-saves the base model (used to import the untouched base into Ollama).

Usage: python -m localclaude_train.merge_export --base <repo or folder> [--adapter <folder>] --output <folder>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from typing import Any, Dict

from localclaude_train.common import dtype_kwargs, emit, log, phase, prepare_tokenizer, run_main, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter and export safetensors (Somnus)")
    parser.add_argument("--base", required=True, help="Hugging Face repo id or local model folder")
    parser.add_argument("--adapter", default=None, help="LoRA adapter folder (omit to export the base model)")
    parser.add_argument("--output", required=True, help="output folder for the merged model")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--device", choices=["cpu", "auto"], default="cpu", help="where to merge (cpu keeps VRAM free)")
    parser.add_argument("--max-shard-size", default="4GB")
    return parser.parse_args()


def has_tokenizer_files(folder: str) -> bool:
    names = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
    return bool(folder) and os.path.isdir(folder) and any(os.path.isfile(os.path.join(folder, n)) for n in names)


def main() -> None:
    args = parse_args()
    started = time.time()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu"

    if args.adapter and not os.path.isfile(os.path.join(args.adapter, "adapter_config.json")):
        raise FileNotFoundError(f"No LoRA adapter found in {args.adapter} (adapter_config.json is missing).")

    phase("loading_model", args.base)
    tokenizer_source = args.adapter if args.adapter and has_tokenizer_files(args.adapter) else args.base
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    model = AutoModelForCausalLM.from_pretrained(args.base, low_cpu_mem_usage=True, **dtype_kwargs(dtype))
    if device == "cuda":
        model.to("cuda")

    if args.adapter:
        from peft import PeftModel

        phase("merging", args.adapter)
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
        log("Adapter merged into the base weights.")

    if device == "cuda":
        model.to("cpu")
    model = model.to(dtype)

    phase("saving", args.output)
    if os.path.isdir(args.output):
        shutil.rmtree(args.output)
    os.makedirs(args.output, exist_ok=True)
    model.config.use_cache = True
    try:
        model.save_pretrained(args.output, max_shard_size=args.max_shard_size, safe_serialization=True)
    except TypeError:
        model.save_pretrained(args.output, max_shard_size=args.max_shard_size)
    had_template = bool(getattr(tokenizer, "chat_template", None))
    prepare_tokenizer(tokenizer)
    tokenizer.padding_side = "left"
    tokenizer.save_pretrained(args.output)

    config_path = os.path.join(args.output, "config.json")
    config: Dict[str, Any] = {}
    if os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    parameters = sum(p.numel() for p in model.parameters())
    files = sorted(os.listdir(args.output))
    summary = {
        "output_dir": os.path.abspath(args.output),
        "base_model": args.base,
        "adapter": os.path.abspath(args.adapter) if args.adapter else None,
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures") or [],
        "dtype": args.dtype,
        "parameters": parameters,
        "chat_template": had_template,
        "files": files,
        "seconds": round(time.time() - started, 1),
    }
    write_json(os.path.join(args.output, "localclaude_export.json"), summary)
    emit("result", **summary)


if __name__ == "__main__":
    run_main(main)
