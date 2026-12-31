"""FP16 LoRA fine-tuning for TinyLlama-1.1B-Chat-v1.0 on Contract Extraction & QA.

Optimized for 4 GB VRAM GPUs (e.g., RTX 2050, Turing sm_75):
  - Uses torch.float16 (no bfloat16 tensor cores on Turing)
  - Gradient checkpointing + batch_size=1 + grad_accum=8
  - No bitsandbytes dependency (cleanly portable to Windows + Linux Docker)
  - Assistant-only cross-entropy loss masking so gradients focus on target JSON/answers
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_TRAIN = ROOT / "data" / "train.jsonl"
DEFAULT_VAL = ROOT / "data" / "val.jsonl"
DEFAULT_OUT = ROOT / "models" / "lora_adapter"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_chat_pair(tokenizer: AutoTokenizer, system: str, user: str, assistant: str) -> tuple[list[int], list[int]]:
    """Tokenize prompt + assistant with TinyLlama chat template and mask prompt tokens (-100)."""
    prompt_msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": assistant}]

    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    # Ensure EOS token is at the end so the model learns when to stop outputting JSON/answers
    if tokenizer.eos_token_id is not None and (not full_ids or full_ids[-1] != tokenizer.eos_token_id):
        full_ids.append(tokenizer.eos_token_id)

    mask_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * mask_len + full_ids[mask_len:]
    return full_ids, labels


class ContractSFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer: AutoTokenizer, max_length: int) -> None:
        self.items: list[dict[str, list[int]]] = []
        skipped = 0
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                ids, labels = format_chat_pair(tokenizer, row["system"], row["user"], row["assistant"])
                if len(ids) > max_length:
                    skipped += 1
                    continue
                self.items.append({"input_ids": ids, "labels": labels})
        print(f"Loaded {len(self.items)} examples from {jsonl_path.name} (skipped {skipped} > {max_length} tokens)")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def collate_fn(batch: list[dict[str, list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad)
        attention_mask.append([1] * len(x["input_ids"]) + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@torch.no_grad()
def evaluate_loss(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += float(out.loss.item())
        steps += 1
    model.train()
    return total_loss / max(1, steps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--val-file", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1400)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 = use all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Training on device={device}, dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = ContractSFTDataset(args.train_file, tokenizer, args.max_length)
    val_ds = ContractSFTDataset(args.val_file, tokenizer, args.max_length)
    if args.max_train_samples > 0:
        train_ds.items = train_ds.items[: args.max_train_samples]

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()

    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    # Baseline val loss before training
    init_val_loss = evaluate_loss(model, val_loader, device)
    print(f"[Epoch 0] initial_val_loss={init_val_loss:.4f}")

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += float(out.loss.item())

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0 or global_step == total_steps:
                    elapsed = time.perf_counter() - start_time
                    avg_train = running_loss / step
                    lr_now = scheduler.get_last_lr()[0]
                    vram = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
                    print(
                        f"  step {global_step}/{total_steps} | epoch {epoch} | "
                        f"train_loss={avg_train:.4f} | lr={lr_now:.2e} | "
                        f"peak_vram={vram:.0f}MB | elapsed={elapsed:.1f}s"
                    )

        avg_train_loss = running_loss / max(1, len(train_loader))
        val_loss = evaluate_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": avg_train_loss, "val_loss": val_loss})
        print(f"[Epoch {epoch}/{args.epochs}] train_loss={avg_train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(args.output_dir)
            print(f"  -> Saved new best LoRA adapter to {args.output_dir} (val_loss={val_loss:.4f})")

    total_time = time.perf_counter() - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
    meta = {
        "base_model": args.model_id,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100 * trainable / total, 4),
        "epochs": args.epochs,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "initial_val_loss": round(init_val_loss, 4),
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
        "training_seconds": round(total_time, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "device": str(device),
        "dtype": str(dtype),
    }
    (args.output_dir / "adapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done in {total_time:.1f}s | peak_vram={peak_vram_mb:.1f}MB | best_val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
