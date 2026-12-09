"""LocalClaude training helpers (SPEC-PHASE3.md §5.2).

Every script in this package is run as a module (``python -m localclaude_train.<script>``) by the LocalClaude
server with ``PYTHONPATH`` pointing at the ``python/`` folder. Scripts talk to the server through JSON lines on
stdout: ``{"type": "metric" | "phase" | "log" | "progress" | "result" | "error", ...}``.

Verified on CPU (Windows 11, Python 3.12.11, torch 2.14.0+cpu, transformers 5.17.0, peft 0.20.0, trl 1.13.0,
datasets 5.0.1, accelerate 1.15.0) with ``hf-internal-testing/tiny-random-LlamaForCausalLM``: ``download`` (byte
progress + result), ``sft`` (train/eval loss, adapter + resume checkpoints), ``merge_export`` with and without an
adapter, ``dpo`` on the merged SFT model, ``probe_env`` and the error path (unknown repo → ``not_found`` kind + hint).
GPU (ROCm/CUDA) and the llama.cpp converter are verified on the target machine after "Set up training environment".
"""

__all__ = ["common"]
