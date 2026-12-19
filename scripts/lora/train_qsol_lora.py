#!/usr/bin/env python3
"""Train a single unified Qwen3.5-0.8B tool-calling LoRA for QwenSOL.

Features:
- Targets Qwen3.5 hybrid layers (Gated Attention + Gated DeltaNet linear_attn + MLP).
- Masks loss to assistant completions only (<|im_start|>assistant ... <|im_end|>).
- Saves standard HuggingFace PEFT adapter AND optionally merges FP16 for safe
  GGUF conversion via llama.cpp/convert_hf_to_gguf.py (avoids V-head reorder risk).

Example:
  python3 train_qsol_lora.py \
    --train ../dataset/train_qwen35.jsonl \
    --eval ../dataset/eval_holdout_qwen35.jsonl \
    --output ./out/qsol-lora-r16 \
    --merge-fp16 ./out/qsol-merged-fp16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# Verified against third_party/llama.cpp/conversion/qwen.py (Qwen3_5TextModel)
QWEN35_TARGET_MODULES = [
    # 6 Gated Attention layers
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # 18 Gated DeltaNet linear_attn layers
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    # Shared SwiGLU MLP
    "gate_proj",
    "up_proj",
    "down_proj",
]


class AssistantOnlyCollator:
    """Computes cross-entropy loss only on assistant response tokens."""

    def __init__(self, tokenizer: Any, max_length: int) -> None:
        self.tok = tokenizer
        self.max_length = max_length
        self.start_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def _find_subseq(self, seq: list[int], sub: list[int], start: int) -> int:
        n = len(sub)
        for i in range(start, len(seq) - n + 1):
            if seq[i : i + n] == sub:
                return i
        return -1

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch_ids: list[list[int]] = []
        batch_labels: list[list[int]] = []
        max_len = 0

        for f in features:
            ids = self.tok.encode(f["text"], add_special_tokens=False)[: self.max_length]
            labels = [-100] * len(ids)
            pos = 0
            while pos < len(ids):
                s = self._find_subseq(ids, self.start_ids, pos)
                if s < 0:
                    break
                content_start = s + len(self.start_ids)
                e = self._find_subseq(ids, self.end_ids, content_start)
                content_end = len(ids) if e < 0 else (e + len(self.end_ids))
                for i in range(content_start, content_end):
                    labels[i] = ids[i]
                pos = content_end
            batch_ids.append(ids)
            batch_labels.append(labels)
            if len(ids) > max_len:
                max_len = len(ids)

        attn_mask = []
        for i in range(len(batch_ids)):
            pad_n = max_len - len(batch_ids[i])
            attn_mask.append([1] * len(batch_ids[i]) + [0] * pad_n)
            batch_ids[i] = batch_ids[i] + [self.pad_id] * pad_n
            batch_labels[i] = batch_labels[i] + [-100] * pad_n

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def pick_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.backends.mps.is_available():
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", default="")
    ap.add_argument("--output", required=True)
    ap.add_argument("--merge-fp16", default="")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = pick_dtype()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # Keep only target modules actually present in the checkpoint.
    present_names = {n.split(".")[-1] for n, _ in model.named_modules()}
    targets = [m for m in QWEN35_TARGET_MODULES if m in present_names]
    if not targets:
        raise RuntimeError("No matching Qwen3.5 projection modules found in base model")
    print(f"Using LoRA target_modules={targets} dtype={dtype}")

    lcfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    data_files: dict[str, str] = {"train": args.train}
    if args.eval:
        data_files["eval"] = args.eval
    ds = load_dataset("json", data_files=data_files)

    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if args.eval else "no",
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        gradient_checkpointing=True,
        remove_unused_columns=False,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds["train"],
        eval_dataset=ds.get("eval"),
        data_collator=AssistantOnlyCollator(tokenizer, args.max_length),
    )
    trainer.train()

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "qsol_train_meta.json").write_text(json.dumps({
        "base_model": args.base_model,
        "target_modules": targets,
        "rank": args.rank,
        "alpha": args.alpha,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "lr": args.lr,
    }, indent=2) + "\n")
    print(f"Saved PEFT adapter to {out_dir}")

    if args.merge_fp16:
        mdir = Path(args.merge_fp16)
        mdir.mkdir(parents=True, exist_ok=True)
        merged = model.merge_and_unload()
        merged.to(torch.float16)
        merged.save_pretrained(str(mdir), safe_serialization=True)
        tokenizer.save_pretrained(str(mdir))
        print(f"Saved merged FP16 checkpoint to {mdir}")


if __name__ == "__main__":
    main()
