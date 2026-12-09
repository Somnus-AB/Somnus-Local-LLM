"""Downloads a Hugging Face model snapshot (safetensors weights, config and tokenizer files only) into the HF cache
(HF_HOME) with byte progress, after checking gated access and free disk space.

Usage: python -m localclaude_train.download --repo Qwen/Qwen3-1.7B [--file config.json ...] [--min-free-factor 2.5]
Without --file the same file selection as the server is used (root-level *.safetensors, *.json, tokenizer files).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
from typing import List, Optional, Tuple

from localclaude_train.common import emit, log, phase, run_main

TOKENIZER_FILES = {"tokenizer.model", "merges.txt", "vocab.txt", "vocab.json", "spiece.model", "sentencepiece.bpe.model", "qwen.tiktoken"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a Hugging Face model for fine-tuning (Somnus)")
    parser.add_argument("--repo", required=True, help="Hugging Face model id, e.g. Qwen/Qwen3-1.7B")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--file", action="append", default=[], help="file to download (repeatable); default: automatic selection")
    parser.add_argument("--min-free-factor", type=float, default=2.5, help="required free disk space as a multiple of the download size")
    parser.add_argument("--max-workers", type=int, default=4)
    return parser.parse_args()


def is_download_file(name: str, has_safetensors: bool) -> bool:
    if "/" in name:
        return False
    lower = name.lower()
    if lower.endswith(".safetensors") or lower == "model.safetensors.index.json":
        return True
    if not has_safetensors and ((lower.startswith("pytorch_model") and lower.endswith(".bin")) or lower == "pytorch_model.bin.index.json"):
        return True
    if lower.endswith(".json"):
        return True
    return lower in TOKENIZER_FILES or lower.endswith(".tiktoken") or lower.endswith(".jinja")


def gb(value: float) -> str:
    return f"{value / (1024 ** 3):.1f}"


def dir_bytes(folder: str) -> int:
    """Bytes in a cache folder; symlinks are skipped so snapshot links don't count their blobs twice."""
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            full = os.path.join(root, name)
            try:
                if os.path.islink(full):
                    continue
                total += os.path.getsize(full)
            except OSError:
                continue
    return total


def existing_parent(path: str) -> str:
    current = os.path.abspath(path)
    while not os.path.exists(current):
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return current


def select_files(siblings: List[Tuple[str, Optional[int]]], wanted: List[str]) -> List[Tuple[str, Optional[int]]]:
    if wanted:
        by_name = dict(siblings)
        missing = [name for name in wanted if name not in by_name]
        if missing:
            raise FileNotFoundError(f"404 Client Error: these files are not in the repository: {', '.join(missing[:5])}")
        return [(name, by_name[name]) for name in wanted]
    has_safetensors = any("/" not in name and name.lower().endswith(".safetensors") for name, _ in siblings)
    return [(name, size) for name, size in siblings if is_download_file(name, has_safetensors)]


def main() -> None:
    args = parse_args()
    repo = args.repo.strip()
    from huggingface_hub import HfApi, constants, snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    phase("checking", repo)
    info = HfApi().model_info(repo, revision=args.revision, files_metadata=True, token=token)
    gated = getattr(info, "gated", False)
    if gated and not token:
        raise PermissionError(
            f"{repo} is a gated repository: accept its license on https://huggingface.co/{repo}, "
            "then add your Hugging Face token in Settings."
        )
    siblings = [(s.rfilename, getattr(s, "size", None)) for s in (info.siblings or [])]
    files = select_files(siblings, [name for name in args.file if name])
    if not any(name.lower().endswith(".safetensors") or name.lower().endswith(".bin") for name, _ in files):
        raise ValueError(f"{repo} has no safetensors weights that can be fine-tuned.")
    total = sum(size or 0 for _, size in files)

    cache_dir = constants.HF_HUB_CACHE
    os.makedirs(cache_dir, exist_ok=True)
    repo_dir = os.path.join(cache_dir, "models--" + repo.replace("/", "--"))
    present = min(dir_bytes(repo_dir), total) if os.path.isdir(repo_dir) else 0
    free = shutil.disk_usage(existing_parent(cache_dir)).free
    needed = args.min_free_factor * total
    if free + present < needed:
        raise OSError(
            28,
            f"Not enough disk space: {repo} is a {gb(total)} GB download and training needs about {gb(needed)} GB free, "
            f"but only {gb(free)} GB is free on the drive of {cache_dir}",
        )

    phase("downloading", f"{len(files)} files, {gb(total)} GB")
    log(f"Downloading {len(files)} files ({gb(total)} GB) from {repo}.")
    emit("progress", step=present, max_steps=total, unit="bytes")
    stop = threading.Event()

    def report() -> None:
        last = -1
        while not stop.wait(1.0):
            done = min(total, dir_bytes(repo_dir)) if os.path.isdir(repo_dir) else 0
            if done != last:
                emit("progress", step=done, max_steps=total, unit="bytes")
                last = done

    reporter = threading.Thread(target=report, name="download-progress", daemon=True)
    reporter.start()
    try:
        path = snapshot_download(
            repo_id=repo,
            revision=args.revision,
            allow_patterns=[name for name, _ in files],
            token=token,
            max_workers=max(1, args.max_workers),
        )
    finally:
        stop.set()
        reporter.join(timeout=3)
    missing = [name for name, _ in files if not os.path.exists(os.path.join(path, name))]
    if missing:
        raise RuntimeError(f"The download is incomplete; missing: {', '.join(missing[:5])}")
    emit("progress", step=total, max_steps=total, unit="bytes")

    config = {}
    config_path = os.path.join(path, "config.json")
    if os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    emit(
        "result",
        path=os.path.abspath(path),
        repo=repo,
        total_bytes=total,
        files=len(files),
        gated=bool(gated),
        model_type=config.get("model_type"),
        architectures=config.get("architectures") or [],
    )


if __name__ == "__main__":
    run_main(main)
