"""Shared helpers for the LocalClaude training scripts: JSON-line protocol, error classification, devices, chat
templates and tokenization with assistant-only labels."""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from typing import Any, Callable, Dict, Iterable, List, Optional

# ───────────────────────────── torch.distributed stubs ─────────────────────────────


def ensure_torch_distributed_stubs() -> bool:
    """Makes `from torch.distributed.tensor import DTensor` importable on PyTorch builds without torch.distributed
    (AMD's Windows ROCm wheels). transformers >= 5 and trl import DTensor unguarded in the Trainer (optimizer setup,
    gradient clipping); with the stub, `isinstance(x, DTensor)` is simply False for every tensor. Returns True when
    the stub was installed."""
    import types

    import torch

    if torch.distributed.is_available() or "torch.distributed.tensor" in sys.modules:
        return False

    class DTensor(torch.Tensor):  # never instantiated
        pass

    class DeviceMesh:  # never instantiated
        pass

    class Placement:
        pass

    class Replicate(Placement):
        pass

    class Shard(Placement):
        def __init__(self, dim: int = 0) -> None:
            self.dim = dim

    def distribute_tensor(tensor: Any, *_args: Any, **_kwargs: Any) -> Any:
        return tensor

    mod = types.ModuleType("torch.distributed.tensor")
    mod.DTensor = DTensor  # type: ignore[attr-defined]
    mod.DeviceMesh = DeviceMesh  # type: ignore[attr-defined]
    mod.Placement = Placement  # type: ignore[attr-defined]
    mod.Replicate = Replicate  # type: ignore[attr-defined]
    mod.Shard = Shard  # type: ignore[attr-defined]
    mod.distribute_tensor = distribute_tensor  # type: ignore[attr-defined]
    mod.__all__ = ["DTensor", "DeviceMesh", "Placement", "Replicate", "Shard", "distribute_tensor"]
    sys.modules["torch.distributed.tensor"] = mod
    torch.distributed.tensor = mod  # type: ignore[attr-defined]

    # trl imports FSDP names at module level (trl.models.utils); never used on a single GPU.
    class FSDPModule:  # never instantiated
        pass

    class FullyShardedDataParallel(torch.nn.Module):  # never instantiated
        pass

    class MixedPrecisionPolicy:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    def fully_shard(module: Any, *_args: Any, **_kwargs: Any) -> Any:
        return module

    fsdp = types.ModuleType("torch.distributed.fsdp")
    fsdp.FSDPModule = FSDPModule  # type: ignore[attr-defined]
    fsdp.FullyShardedDataParallel = FullyShardedDataParallel  # type: ignore[attr-defined]
    fsdp.MixedPrecisionPolicy = MixedPrecisionPolicy  # type: ignore[attr-defined]
    fsdp.fully_shard = fully_shard  # type: ignore[attr-defined]
    fsdp.__path__ = []  # type: ignore[attr-defined]  # behaves like a package for submodule imports
    fsdp_impl = types.ModuleType("torch.distributed.fsdp.fully_sharded_data_parallel")
    fsdp_impl.FullyShardedDataParallel = FullyShardedDataParallel  # type: ignore[attr-defined]
    fsdp.fully_sharded_data_parallel = fsdp_impl  # type: ignore[attr-defined]
    sys.modules["torch.distributed.fsdp"] = fsdp
    sys.modules["torch.distributed.fsdp.fully_sharded_data_parallel"] = fsdp_impl
    torch.distributed.fsdp = fsdp  # type: ignore[attr-defined]
    return True


# ───────────────────────────── protocol ─────────────────────────────


def setup_stdio() -> None:
    """UTF-8, line-buffered stdout/stderr (Windows consoles default to a legacy code page)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)  # type: ignore[attr-defined]
        except Exception:
            pass


def _json_default(value: Any) -> Any:
    try:
        number = float(value)
        return clean_number(number)
    except Exception:
        return str(value)


def clean_number(value: Any) -> Optional[float]:
    """float, or None for missing / NaN / infinite values (JSON has no NaN)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def emit(event_type: str, **fields: Any) -> None:
    """Writes one protocol line to stdout."""
    record = {"type": event_type}
    record.update(fields)
    line = json.dumps(record, ensure_ascii=False, default=_json_default)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def log(message: str, level: str = "info") -> None:
    emit("log", level=level, message=message)


def phase(name: str, detail: Optional[str] = None) -> None:
    emit("phase", phase=name, detail=detail)


# ───────────────────────────── errors ─────────────────────────────

OOM_HINT = (
    "Out of memory. Try a smaller base model (0.5-3B parameters), a lower max sequence length (e.g. 512 or 1024), "
    "batch size 1 with more gradient accumulation, or a lower LoRA rank. Close other programs that use the GPU "
    "(Somnus already unloads Ollama models before training)."
)


def classify_error(exc: BaseException) -> "tuple[str, Optional[str]]":
    """Returns (kind, hint) for an exception so the UI can show an actionable message."""
    text = f"{type(exc).__name__}: {exc}"
    lower = text.lower()
    if isinstance(exc, MemoryError) or "out of memory" in lower or "outofmemoryerror" in lower or "not enough memory" in lower:
        return "oom", OOM_HINT
    if "defaultcpuallocator" in lower and "allocate" in lower:
        return "oom", OOM_HINT
    if "gated" in lower or "401 client error" in lower or "403 client error" in lower or "access to model" in lower:
        return "auth", (
            "This Hugging Face repository is gated or private. Accept its license on huggingface.co and add a "
            "Hugging Face token in Settings, or pick an ungated model."
        )
    if "repositorynotfound" in lower or "404 client error" in lower or "is not a local folder and is not a valid model identifier" in lower:
        return "not_found", "Check the Hugging Face repo id (e.g. Qwen/Qwen2.5-1.5B-Instruct) or the local folder path."
    if "no space left on device" in lower or "errno 28" in lower or "not enough space on the disk" in lower:
        return "disk", "The disk is full. Free some space (models and checkpoints need several GB) and try again."
    if "connectionerror" in lower or "max retries exceeded" in lower or "timed out" in lower or "offline" in lower:
        return "network", "Could not reach Hugging Face. Check the internet connection (or use a model that is already downloaded)."
    if "torch.cuda.is_available() is false" in lower or "no gpu" in lower:
        return "device", "PyTorch cannot use the GPU. Re-run 'Set up training environment' or choose the CPU device."
    if sys.platform == "win32" and isinstance(exc, (FileNotFoundError, OSError)):
        paths = [p for p in (getattr(exc, "filename", None), getattr(exc, "filename2", None)) if isinstance(p, str)]
        if any(len(p) >= 250 for p in paths):
            return "path_too_long", (
                "A file path is longer than Windows allows (260 characters). Enable long paths "
                "(Group Policy 'Enable Win32 long paths') or use a data folder with a shorter path (LOCALCLAUDE_DATA_DIR)."
            )
    return "error", None


def run_main(main: Callable[[], None]) -> None:
    """Runs a script's main(); exceptions become one `error` line and exit code 1."""
    setup_stdio()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        main()
    except KeyboardInterrupt:
        emit("error", message="Interrupted.", kind="interrupted", hint=None)
        sys.exit(130)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - report everything to the server
        kind, hint = classify_error(exc)
        emit(
            "error",
            message=f"{type(exc).__name__}: {exc}"[:4000],
            kind=kind,
            hint=hint,
            traceback=traceback.format_exc()[-6000:],
        )
        sys.exit(1)


# ───────────────────────────── files ─────────────────────────────


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON ({exc.msg})") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number}: each line must be a JSON object")
            rows.append(value)
    return rows


def write_json(path: str, value: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, default=_json_default)
    os.replace(tmp, path)


def latest_checkpoint(folder: str) -> Optional[str]:
    """Newest complete `checkpoint-<step>` folder inside `folder`, or None.

    A folder without `trainer_state.json` was cut off while saving (process killed) and is skipped, so a resume
    falls back to the previous checkpoint instead of crashing. lora.ts `latestCheckpoint` uses the same rule.
    """
    if not os.path.isdir(folder):
        return None
    best: "tuple[int, Optional[str]]" = (-1, None)
    for name in os.listdir(folder):
        if not name.startswith("checkpoint-"):
            continue
        try:
            step = int(name.split("-", 1)[1])
        except ValueError:
            continue
        full = os.path.join(folder, name)
        if os.path.isdir(full) and step > best[0] and os.path.isfile(os.path.join(full, "trainer_state.json")):
            best = (step, full)
    return best[1]


# ───────────────────────────── devices & dtypes ─────────────────────────────


def resolve_device(requested: str) -> str:
    """'cuda' (NVIDIA CUDA or AMD ROCm — both use the torch.cuda API) or 'cpu'."""
    import torch

    has_gpu = bool(torch.cuda.is_available())
    if requested == "cpu":
        return "cpu"
    if requested == "gpu":
        if not has_gpu:
            raise RuntimeError(
                "A GPU was requested but torch.cuda.is_available() is False — PyTorch cannot use a GPU in this environment."
            )
        return "cuda"
    return "cuda" if has_gpu else "cpu"


def gpu_backend() -> Optional[str]:
    import torch

    if not torch.cuda.is_available():
        return None
    return "rocm" if getattr(torch.version, "hip", None) else "cuda"


def pick_dtype(device: str) -> Any:
    import torch

    if device == "cuda":
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16
    return torch.float32


def dtype_name(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


def transformers_version() -> "tuple[int, int]":
    import transformers

    parts = transformers.__version__.split(".")
    try:
        return int(parts[0]), int("".join(ch for ch in parts[1] if ch.isdigit()) or 0)
    except (IndexError, ValueError):
        return 0, 0


def dtype_kwargs(dtype: Any) -> Dict[str, Any]:
    """transformers ≥ 4.56 renamed from_pretrained(torch_dtype=…) to dtype=…."""
    major, minor = transformers_version()
    if (major, minor) >= (4, 56):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def filter_kwargs(target: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Keeps only kwargs a dataclass (TrainingArguments/DPOConfig) or callable accepts — APIs move between versions."""
    import dataclasses
    import inspect

    names: Optional[set] = None
    if dataclasses.is_dataclass(target):
        names = {field.name for field in dataclasses.fields(target)}
    else:
        try:
            params = inspect.signature(target).parameters
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                names = set(params)
        except (TypeError, ValueError):
            names = None
    if names is None:
        return dict(kwargs)
    dropped = [key for key in kwargs if key not in names]
    if dropped:
        log(f"Skipping options not supported by this library version: {', '.join(sorted(dropped))}", level="debug")
    return {key: value for key, value in kwargs.items() if key in names}


# ───────────────────────────── tokenizer & chat template ─────────────────────────────

FALLBACK_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def prepare_tokenizer(tokenizer: Any) -> None:
    """Ensures a chat template and a pad token WITHOUT adding tokens (so embeddings never need resizing)."""
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = FALLBACK_CHAT_TEMPLATE
        log("The tokenizer has no chat template; using a ChatML-style template.", level="warning")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif getattr(tokenizer, "unk_token", None) is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            vocab = tokenizer.get_vocab()
            first = min(vocab, key=vocab.get) if vocab else None
            if first is None:
                raise RuntimeError("The tokenizer has no tokens to use for padding.")
            tokenizer.pad_token = first
    tokenizer.padding_side = "right"


def normalize_messages(raw: Any, system_prompt: str = "") -> List[Dict[str, str]]:
    """Validated [{role, content}] with an optional system prompt prepended when the example has none."""
    if not isinstance(raw, list):
        return []
    messages: List[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            continue
        messages.append({"role": role, "content": content})
    if system_prompt and messages and messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


def _render(tokenizer: Any, messages: List[Dict[str, str]], add_generation_prompt: bool) -> str:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    if not isinstance(text, str):
        text = tokenizer.decode(text)
    return text


def _ids(tokenizer: Any, text: str) -> List[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def tokenize_chat(tokenizer: Any, messages: List[Dict[str, str]], max_len: int) -> Optional[Dict[str, List[int]]]:
    """input_ids/attention_mask/labels for one conversation; only assistant tokens are trained (labels ≠ -100).
    Returns None when no assistant token fits in max_len."""
    if not any(m["role"] == "assistant" for m in messages):
        return None
    full_ids = _ids(tokenizer, _render(tokenizer, messages, add_generation_prompt=False))
    labels = [-100] * len(full_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = messages[:index]
        start = len(_ids(tokenizer, _render(tokenizer, prefix, add_generation_prompt=True))) if prefix else 0
        end = len(_ids(tokenizer, _render(tokenizer, messages[: index + 1], add_generation_prompt=False)))
        start = max(0, min(start, len(full_ids)))
        end = max(start, min(end, len(full_ids)))
        for position in range(start, end):
            labels[position] = full_ids[position]
    if eos_should_append(tokenizer, full_ids, messages):
        full_ids.append(tokenizer.eos_token_id)
        labels.append(tokenizer.eos_token_id)
    full_ids = full_ids[:max_len]
    labels = labels[:max_len]
    if all(label == -100 for label in labels):
        return None
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def eos_should_append(tokenizer: Any, ids: List[int], messages: List[Dict[str, str]]) -> bool:
    """Templates that don't end an assistant turn with a special token (the fallback template on a tokenizer whose
    eos isn't <|im_end|>) still need the model to learn to stop: append eos when the rendered text lacks it."""
    eos = tokenizer.eos_token_id
    if eos is None or not ids or messages[-1]["role"] != "assistant":
        return False
    tail = ids[-3:]
    return eos not in tail and not any(tid in getattr(tokenizer, "all_special_ids", []) for tid in tail)


class ListDataset:
    """Minimal map-style dataset over a list of feature dicts (avoids `datasets` overhead for small sets)."""

    def __init__(self, rows: List[Dict[str, List[int]]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, List[int]]:
        return self.rows[index]


def make_collator(pad_token_id: int, pad_to_multiple_of: Optional[int] = None) -> Callable[[List[Dict[str, List[int]]]], Dict[str, Any]]:
    import torch

    def collate(batch: List[Dict[str, List[int]]]) -> Dict[str, Any]:
        longest = max(len(item["input_ids"]) for item in batch)
        if pad_to_multiple_of:
            longest = int(math.ceil(longest / pad_to_multiple_of) * pad_to_multiple_of)
        input_ids, attention, labels = [], [], []
        for item in batch:
            pad = longest - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


# ───────────────────────────── trainer callback ─────────────────────────────

_METRIC_KEYS = {"loss", "eval_loss", "learning_rate", "epoch", "grad_norm"}


def make_metrics_callback() -> Any:
    """A transformers TrainerCallback that reports progress and every logged metric as JSON lines."""
    from transformers import TrainerCallback

    class JsonLinesCallback(TrainerCallback):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            self.started = time.time()

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            self.started = time.time()
            emit("progress", step=int(state.global_step), max_steps=int(state.max_steps or 0), epoch=clean_number(state.epoch) or 0.0)

        def on_log(self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
            logs = logs or {}
            loss = clean_number(logs.get("loss"))
            eval_loss = clean_number(logs.get("eval_loss"))
            if loss is None and eval_loss is None:
                summary = {k: clean_number(v) for k, v in logs.items() if clean_number(v) is not None}
                if summary:
                    emit("log", level="info", message="Training summary", summary=summary)
                return
            extra = {
                key: clean_number(value)
                for key, value in logs.items()
                if key not in _METRIC_KEYS and clean_number(value) is not None
            }
            emit(
                "metric",
                step=int(state.global_step),
                max_steps=int(state.max_steps or 0),
                epoch=clean_number(state.epoch) or 0.0,
                loss=loss,
                eval_loss=eval_loss,
                learning_rate=clean_number(logs.get("learning_rate")),
                grad_norm=clean_number(logs.get("grad_norm")),
                elapsed=round(time.time() - self.started, 2),
                extra=extra,
            )

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            emit("log", level="info", message=f"Checkpoint saved at step {state.global_step}", checkpoint_step=int(state.global_step))

    return JsonLinesCallback()


def count_parameters(model: Any) -> "tuple[int, int]":
    trainable = 0
    total = 0
    for param in model.parameters():
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count
    return trainable, total


def iter_chunks(items: Iterable[Any], size: int) -> Iterable[List[Any]]:
    batch: List[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch
