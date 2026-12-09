"""Supervised LoRA fine-tuning on chat examples (transformers + peft; Unsloth when available on a GPU).

Input: JSONL with {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}]} per line.
Output: a LoRA adapter + tokenizer in --output (checkpoints in --output/checkpoints for --resume).

Usage: python -m localclaude_train.sft --model Qwen/Qwen2.5-1.5B-Instruct --data train.jsonl --output adapter
"""

from __future__ import annotations

import argparse
import os
import random
import time
from typing import Any, Dict, List

from localclaude_train.common import (
    ensure_torch_distributed_stubs,
    ListDataset,
    count_parameters,
    dtype_kwargs,
    dtype_name,
    emit,
    filter_kwargs,
    gpu_backend,
    latest_checkpoint,
    load_jsonl,
    log,
    make_collator,
    make_metrics_callback,
    normalize_messages,
    phase,
    pick_dtype,
    prepare_tokenizer,
    resolve_device,
    run_main,
    tokenize_chat,
    write_json,
)


MAX_EVAL_EXAMPLES = 150


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA supervised fine-tuning (Somnus)")
    parser.add_argument("--model", required=True, help="Hugging Face repo id or local model folder")
    parser.add_argument("--data", required=True, help="training JSONL (chat messages)")
    parser.add_argument("--output", required=True, help="adapter output folder")
    parser.add_argument("--eval-data", default=None, help="optional eval JSONL; otherwise --eval-split is held out")
    parser.add_argument("--eval-split", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (-1 = use epochs)")
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--system-prompt", default="", help="system message added to examples without one")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="resume from the newest checkpoint in --output/checkpoints")
    parser.add_argument("--unsloth", choices=["auto", "off"], default="auto")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    return parser.parse_args()


def load_examples(path: str, system_prompt: str) -> List[List[Dict[str, str]]]:
    conversations: List[List[Dict[str, str]]] = []
    skipped = 0
    for row in load_jsonl(path):
        messages = normalize_messages(row.get("messages"), system_prompt)
        if messages and any(m["role"] == "assistant" for m in messages):
            conversations.append(messages)
        else:
            skipped += 1
    if skipped:
        log(f"Skipped {skipped} rows without a valid messages list containing an assistant reply.", level="warning")
    return conversations


def try_unsloth(args: argparse.Namespace, device: str) -> Any:
    """(model, tokenizer) from Unsloth, or None when it is unavailable/unsupported (falls back to peft)."""
    if args.unsloth != "auto" or device != "cuda":
        return None
    # Unsloth's import patches transformers before it fails on builds without torch.distributed (AMD's Windows
    # ROCm wheels), which then breaks the plain transformers + peft trainer too ("torch._C._distributed_c10d").
    import torch

    if not torch.distributed.is_available():
        log("Unsloth not used (this PyTorch build has no torch.distributed); training with transformers + peft.", level="info")
        return None
    try:
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        log(f"Unsloth not used ({type(exc).__name__}: {exc}); training with transformers + peft.", level="info")
        return None
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model, max_seq_length=args.max_seq_len, dtype=None, load_in_4bit=False
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
        )
        log("Using Unsloth for faster training.")
        return model, tokenizer
    except Exception as exc:  # noqa: BLE001
        log(f"Unsloth failed to load this model ({type(exc).__name__}: {exc}); falling back to transformers + peft.", level="warning")
        return None


def main() -> None:
    args = parse_args()
    started = time.time()
    random.seed(args.seed)

    phase("loading_data", args.data)
    train_conversations = load_examples(args.data, args.system_prompt)
    if not train_conversations:
        raise ValueError("The training data has no usable examples (each needs at least one assistant message).")
    eval_conversations: List[List[Dict[str, str]]] = []
    if args.eval_data:
        eval_conversations = load_examples(args.eval_data, args.system_prompt)
    elif args.eval_split > 0 and len(train_conversations) >= 20:
        shuffled = train_conversations[:]
        random.shuffle(shuffled)
        # 150 held-out conversations give a stable loss; more only makes every evaluation slower.
        n_eval = min(MAX_EVAL_EXAMPLES, max(1, int(round(len(shuffled) * args.eval_split))))
        eval_conversations, train_conversations = shuffled[:n_eval], shuffled[n_eval:]
    log(f"{len(train_conversations)} training and {len(eval_conversations)} eval examples.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    if ensure_torch_distributed_stubs():
        log("This PyTorch build has no torch.distributed; using a stub so the Trainer can run on one GPU.", level="info")

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = pick_dtype(device)
    backend = gpu_backend() if device == "cuda" else None
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else None
    emit("log", level="info", message=f"Device: {device}{f' ({backend}, {gpu_name})' if backend else ''}, dtype {dtype_name(dtype)}", device=device, backend=backend, gpu=gpu_name)

    phase("loading_model", args.model)
    unsloth = try_unsloth(args, device)
    used_unsloth = unsloth is not None
    if unsloth is not None:
        model, tokenizer = unsloth
        prepare_tokenizer(tokenizer)
    else:
        from peft import LoraConfig, get_peft_model

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        prepare_tokenizer(tokenizer)
        model = AutoModelForCausalLM.from_pretrained(args.model, low_cpu_mem_usage=True, **dtype_kwargs(dtype))
        if device == "cuda":
            model.to("cuda")
        model.config.use_cache = False
        if not args.no_gradient_checkpointing:
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        lora = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    trainable, total = count_parameters(model)
    log(f"Trainable parameters: {trainable:,} of {total:,} ({100.0 * trainable / max(total, 1):.2f}%).")

    phase("tokenizing")
    train_rows = [row for row in (tokenize_chat(tokenizer, c, args.max_seq_len) for c in train_conversations) if row]
    eval_rows = [row for row in (tokenize_chat(tokenizer, c, args.max_seq_len) for c in eval_conversations) if row]
    dropped = len(train_conversations) - len(train_rows)
    if dropped:
        log(f"{dropped} training examples had no assistant tokens within {args.max_seq_len} tokens and were skipped.", level="warning")
    if not train_rows:
        raise ValueError(f"No training example fits in max sequence length {args.max_seq_len}. Increase it.")
    truncated = sum(1 for row in train_rows if len(row["input_ids"]) >= args.max_seq_len)
    if truncated:
        log(f"{truncated} examples were truncated to {args.max_seq_len} tokens.", level="warning")

    os.makedirs(args.output, exist_ok=True)
    checkpoints = os.path.join(args.output, "checkpoints")
    steps_per_epoch = max(1, len(train_rows) // max(1, args.batch_size * args.grad_accum))
    planned_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs + 0.999)
    warmup_steps = int(planned_steps * max(0.0, args.warmup_ratio))
    eval_steps = max(1, planned_steps // 10)
    training_kwargs: Dict[str, Any] = dict(
        output_dir=checkpoints,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=max(1, args.save_steps),
        save_total_limit=2,
        eval_strategy="steps" if eval_rows else "no",
        eval_steps=eval_steps,
        bf16=device == "cuda" and dtype == torch.bfloat16 and not used_unsloth,
        fp16=device == "cuda" and dtype == torch.float16 and not used_unsloth,
        use_cpu=device == "cpu",
        report_to=[],
        disable_tqdm=True,
        remove_unused_columns=False,
        dataloader_pin_memory=device == "cuda",
        optim="adamw_torch",
        seed=args.seed,
    )
    training_args = TrainingArguments(**filter_kwargs(TrainingArguments, training_kwargs))
    trainer_kwargs: Dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train_rows),
        eval_dataset=ListDataset(eval_rows) if eval_rows else None,
        data_collator=make_collator(tokenizer.pad_token_id, 8 if device == "cuda" else None),
        processing_class=tokenizer,
        tokenizer=tokenizer,
        callbacks=[make_metrics_callback()],
    )
    trainer = Trainer(**filter_kwargs(Trainer.__init__, trainer_kwargs))

    resume_from = latest_checkpoint(checkpoints) if args.resume else None
    if resume_from:
        log(f"Resuming from {resume_from}")
    phase("training", f"{planned_steps} steps planned")
    train_output = trainer.train(resume_from_checkpoint=resume_from)

    final_eval_loss = None
    if eval_rows:
        phase("evaluating")
        metrics = trainer.evaluate()
        final_eval_loss = metrics.get("eval_loss")
        emit("metric", step=int(trainer.state.global_step), max_steps=int(trainer.state.max_steps or 0), epoch=float(trainer.state.epoch or 0), loss=None, eval_loss=final_eval_loss, learning_rate=None, grad_norm=None, elapsed=round(time.time() - started, 2), extra={})

    phase("saving", args.output)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    summary = {
        "adapter_dir": os.path.abspath(args.output),
        "base_model": args.model,
        "train_loss": getattr(train_output, "training_loss", None),
        "eval_loss": final_eval_loss,
        "steps": int(trainer.state.global_step),
        "examples": len(train_rows),
        "eval_examples": len(eval_rows),
        "device": device,
        "backend": backend,
        "dtype": dtype_name(dtype),
        "unsloth": used_unsloth,
        "seconds": round(time.time() - started, 1),
    }
    write_json(os.path.join(args.output, "training_summary.json"), summary)
    emit("result", **summary)


if __name__ == "__main__":
    run_main(main)
