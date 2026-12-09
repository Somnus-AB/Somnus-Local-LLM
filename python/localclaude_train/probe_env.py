"""Reports the training environment as one JSON `result` line: Python, package versions, what torch can use (ROCm /
CUDA / CPU) and whether the llama.cpp GGUF converter works.

Usage: python -m localclaude_train.probe_env [--llama-cpp <dir>] [--skip-torch]
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from importlib import metadata
from typing import Any, Dict, List, Optional

from localclaude_train.common import emit, run_main

PACKAGES = [
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "safetensors",
    "huggingface_hub",
    "gguf",
    "unsloth",
    "sentencepiece",
    "protobuf",
    "numpy",
    "torchvision",
    "torchaudio",
]


def package_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
        except Exception:
            versions[name] = None
    return versions


def probe_torch(errors: List[str]) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "importable": False,
        "version": None,
        "cuda_available": False,
        "hip_version": None,
        "cuda_version": None,
        "device_name": None,
        "memory_gb": None,
        "bf16": None,
        "gpu_works": False,
    }
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        errors.append(f"import torch failed: {type(exc).__name__}: {exc}")
        return info
    info["importable"] = True
    info["version"] = torch.__version__
    info["hip_version"] = getattr(torch.version, "hip", None)
    info["cuda_version"] = getattr(torch.version, "cuda", None)
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        errors.append(f"torch.cuda.is_available() failed: {exc}")
    if info["cuda_available"]:
        try:
            info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["memory_gb"] = round(props.total_memory / (1024**3), 2)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"reading GPU properties failed: {exc}")
        try:
            info["bf16"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            info["bf16"] = None
        try:
            value = (torch.ones(4, device="cuda") * 2).sum().item()
            info["gpu_works"] = abs(value - 8.0) < 1e-6
        except Exception as exc:  # noqa: BLE001
            errors.append(f"a test computation on the GPU failed: {type(exc).__name__}: {exc}")
    return info


def probe_converter(llama_cpp: Optional[str], errors: List[str]) -> Dict[str, Any]:
    result: Dict[str, Any] = {"path": None, "available": False, "gguf_importable": False}
    if not llama_cpp:
        return result
    script = os.path.join(llama_cpp, "convert_hf_to_gguf.py")
    if not os.path.isfile(script):
        return result
    result["path"] = script
    try:
        gguf_py = os.path.join(llama_cpp, "gguf-py")
        if os.path.isdir(gguf_py) and gguf_py not in sys.path:
            sys.path.insert(0, gguf_py)
        import gguf  # noqa: F401

        result["gguf_importable"] = True
    except Exception as exc:  # noqa: BLE001
        errors.append(f"import gguf failed: {exc}")
    result["available"] = bool(result["gguf_importable"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe the Somnus training environment")
    parser.add_argument("--llama-cpp", default=None, help="llama.cpp checkout containing convert_hf_to_gguf.py")
    parser.add_argument("--skip-torch", action="store_true", help="do not import torch (fast)")
    args = parser.parse_args()

    errors: List[str] = []
    packages = package_versions()
    torch_info = probe_torch(errors) if (packages.get("torch") and not args.skip_torch) else {
        "importable": False,
        "version": packages.get("torch"),
        "cuda_available": False,
        "hip_version": None,
        "cuda_version": None,
        "device_name": None,
        "memory_gb": None,
        "bf16": None,
        "gpu_works": False,
    }
    converter = probe_converter(args.llama_cpp, errors)
    emit(
        "result",
        python=platform.python_version(),
        executable=sys.executable,
        platform=sys.platform,
        packages=packages,
        torch=torch_info,
        converter=converter,
        errors=errors,
    )


if __name__ == "__main__":
    run_main(main)
