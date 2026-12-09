"""Direct Preference Optimization with a LoRA adapter (TRL DPOTrainer; the frozen base is the reference model).

Input: JSONL with {"prompt": "...", "chosen": "...", "rejected": "..."} per line.
Output: a LoRA adapter + tokenizer in --output.

Usage: python -m localclaude_train.dpo --model <repo or merged folder> --data pairs.jsonl --output adapter
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any, Dict, List

from localclaude_train.common import (
    ensure_torch_distributed_stubs,
    count_parameters,
    dtype_kwargs,
    dtype_name,
    emit,
    filter_kwargs,
    gpu_backend,
    latest_checkpoint,
    load_jsonl,
    log,
    make_metrics_callback,
    phase,
    pick_dtype,
    prepare_tokenizer,
    resolve_device,
    run_main,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA DPO training (Somnus)")
    parser.add_argument("--model", required=True, help="Hugging Face repo id or local model folder")
    parser.add_argument("--data", required=True, help="preference JSONL (prompt/chosen/rejected)")
    parser.add_argument("--output", required=True, help="adapter output folder")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_pairs(path: str, system_prompt: str) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    skipped = 0
    for row in load_jsonl(path):
        prompt, chosen, rejected = row.get("prompt"), row.get("chosen"), row.get("rejected")
        if not all(isinstance(v, str) and v.strip() for v in (prompt, chosen, rejected)) or chosen == rejected:
            skipped += 1
            continue
        prompt_messages = [{"role": "user", "content": prompt}]
        if system_prompt:
            prompt_messages.insert(0, {"role": "system", "content": system_prompt})
        pairs.append(
            {
                "prompt": prompt_messages,
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
            }
        )
    if skipped:
        log(f"Skipped {skipped} rows without distinct non-empty prompt/chosen/rejected strings.", level="warning")
    return pairs


def main() -> None:
    args = parse_args()
    started = time.time()

    phase("loading_data", args.data)
    pairs = load_pairs(args.data, args.system_prompt)
    if not pairs:
        raise ValueError("The preference data has no usable pairs (prompt, chosen and rejected must be non-empty and differ).")
    log(f"{len(pairs)} preference pairs.")

    import torch

    if ensure_torch_distributed_stubs():
        log("This PyTorch build has no torch.distributed; using a stub so the Trainer can run on one GPU.", level="info")
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = pick_dtype(device)
    backend = gpu_backend() if device == "cuda" else None
    emit("log", level="info", message=f"Device: {device}{f' ({backend})' if backend else ''}, dtype {dtype_name(dtype)}", device=device, backend=backend)

    phase("loading_model", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prepare_tokenizer(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, low_cpu_mem_usage=True, **dtype_kwargs(dtype))
    if device == "cuda":
        model.to("cuda")
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    os.makedirs(args.output, exist_ok=True)
    checkpoints = os.path.join(args.output, "checkpoints")
    steps_per_epoch = max(1, len(pairs) // max(1, args.batch_size * args.grad_accum))
    planned_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs + 0.999)
    config_kwargs: Dict[str, Any] = dict(
        output_dir=checkpoints,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=int(planned_steps * max(0.0, args.warmup_ratio)),
        beta=args.beta,
        max_length=args.max_seq_len,
        max_prompt_length=max(16, args.max_seq_len // 2),
        logging_steps=1,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=max(1, args.save_steps),
        save_total_limit=2,
        bf16=device == "cuda" and dtype == torch.bfloat16,
        fp16=device == "cuda" and dtype == torch.float16,
        use_cpu=device == "cpu",
        report_to=[],
        disable_tqdm=True,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_pin_memory=device == "cuda",
        seed=args.seed,
    )
    config = DPOConfig(**filter_kwargs(DPOConfig, config_kwargs))
    trainer_kwargs: Dict[str, Any] = dict(
        model=model,
        ref_model=None,
        args=config,
        train_dataset=Dataset.from_list(pairs),
        processing_class=tokenizer,
        tokenizer=tokenizer,
        peft_config=lora,
        callbacks=[make_metrics_callback()],
    )
    trainer = DPOTrainer(**filter_kwargs(DPOTrainer.__init__, trainer_kwargs))
    trainable, total = count_parameters(trainer.model)
    log(f"Trainable parameters: {trainable:,} of {total:,} ({100.0 * trainable / max(total, 1):.2f}%).")

    resume_from = latest_checkpoint(checkpoints) if args.resume else None
    if resume_from:
        log(f"Resuming from {resume_from}")
    phase("training", f"{planned_steps} steps planned")
    train_output = trainer.train(resume_from_checkpoint=resume_from)

    phase("saving", args.output)
    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    summary = {
        "adapter_dir": os.path.abspath(args.output),
        "base_model": args.model,
        "train_loss": getattr(train_output, "training_loss", None),
        "steps": int(trainer.state.global_step),
        "pairs": len(pairs),
        "device": device,
        "backend": backend,
        "dtype": dtype_name(dtype),
        "seconds": round(time.time() - started, 1),
    }
    write_json(os.path.join(args.output, "training_summary.json"), summary)
    emit("result", **summary)


if __name__ == "__main__":
    run_main(main)
