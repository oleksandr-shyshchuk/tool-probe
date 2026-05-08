"""LoRA fine-tuning for tool-calling on BFCL train split.

Supports Llama and Qwen models with their respective chat templates.

Usage:
    # Sanity check: overfit 100 samples
    python scripts/finetune_lora.py \
        --model meta-llama/Llama-3.2-3B-Instruct \
        --data-dir data/finetune/seed42 \
        --format sysprompt \
        --output models/llama-3.2-3b-lora-sanity \
        --max-samples 100 --epochs 50 --no-early-stopping

    # Full run: Llama
    python scripts/finetune_lora.py \
        --model meta-llama/Llama-3.2-3B-Instruct \
        --data-dir data/finetune/seed42 \
        --format sysprompt \
        --output models/llama-3.2-3b-lora

    # Full run: Qwen (native tools)
    python scripts/finetune_lora.py \
        --model Qwen/Qwen2.5-3B-Instruct \
        --data-dir data/finetune/seed42 \
        --format native \
        --output models/qwen2.5-3b-lora
"""

import argparse
import json
import math
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from rich.console import Console
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

console = Console()

LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


class ChatDataset(Dataset):
    """Dataset that tokenizes chat messages for causal LM fine-tuning.

    Masks the loss on all tokens except the assistant's response.

    Truncation handling: when ``len(prefix_text) >= max_length``, the assistant
    response is fully or partially evicted by ``max_length`` truncation, so
    label-masking would produce zero training tokens. Such samples are
    detected at construction time and dropped, with a one-time log line, to
    avoid silent gradient-free batches that would slightly bias the data
    distribution toward shorter prompts.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 2048,
        format_type: str = "sysprompt",
        max_samples: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.format_type = format_type

        raw_samples = []
        with open(data_path) as f:
            for line in f:
                if line.strip():
                    raw_samples.append(json.loads(line))
                    if max_samples and len(raw_samples) >= max_samples:
                        break

        # Pre-flight truncation check: drop samples where the assistant span is
        # fully evicted by max_length truncation. Cheaper than discovering it
        # during training (which silently produces zero-gradient batches).
        self.samples = []
        n_dropped_full = 0
        for sample in raw_samples:
            text, prefix_text = self._render_texts(sample)
            full_len = len(self.tokenizer(
                text, truncation=True, max_length=self.max_length,
            )["input_ids"])
            prefix_len = len(self.tokenizer(
                prefix_text, truncation=True, max_length=self.max_length,
            )["input_ids"])
            if prefix_len >= full_len:
                # No assistant tokens survive truncation — labels would be all -100.
                n_dropped_full += 1
                continue
            self.samples.append(sample)

        if n_dropped_full > 0:
            console.print(
                f"  [yellow]ChatDataset({Path(data_path).name}): "
                f"dropped {n_dropped_full}/{len(raw_samples)} samples "
                f"({n_dropped_full / max(len(raw_samples), 1) * 100:.2f}%) "
                f"where prefix_len >= full_len at max_length={max_length} "
                f"(no assistant tokens to train on after truncation).[/yellow]"
            )

    def _render_texts(self, sample: dict) -> tuple[str, str]:
        """Render full and prefix-only chat strings for a sample.

        Returns (full_text, prefix_text). The prefix is constructed by
        excluding the assistant turn(s) and adding the generation prompt, so
        ``prefix_text`` is a literal string-prefix of ``full_text`` for all
        chat templates we use (Llama, Qwen, Mistral, Phi).
        """
        messages = sample["messages"]
        tools = sample.get("tools")

        if self.format_type == "native" and tools:
            text = self.tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=False,
            )
        else:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )

        messages_no_assistant = [m for m in messages if m["role"] != "assistant"]
        if self.format_type == "native" and tools:
            prefix_text = self.tokenizer.apply_chat_template(
                messages_no_assistant, tools=tools, tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prefix_text = self.tokenizer.apply_chat_template(
                messages_no_assistant, tokenize=False, add_generation_prompt=True,
            )
        return text, prefix_text

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text, prefix_text = self._render_texts(sample)

        full = self.tokenizer(
            text, truncation=True, max_length=self.max_length, return_tensors="pt",
        )
        prefix = self.tokenizer(
            prefix_text, truncation=True, max_length=self.max_length, return_tensors="pt",
        )

        input_ids = full["input_ids"].squeeze(0)
        attention_mask = full["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        # Mask prefix tokens (system + user) — only train on assistant response.
        # Pre-flight in __init__ guarantees prefix_len < full_len so at least
        # one assistant token survives.
        prefix_len = prefix["input_ids"].shape[1]
        labels[:prefix_len] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for tool calling")
    parser.add_argument("--model", required=True, help="HF model name")
    parser.add_argument("--data-dir", required=True, help="Directory with train/val JSONL")
    parser.add_argument("--format", choices=["sysprompt", "native"], default="sysprompt",
                        help="Chat format: sysprompt (Llama) or native (Qwen)")
    parser.add_argument("--output", required=True, help="Output directory for LoRA adapter")

    # LoRA config
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.1)

    # Training config
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit samples (for sanity check)")
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Enable gradient checkpointing (saves VRAM)")

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)

    console.print(f"[bold]Loading model: {args.model}[/bold]")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    console.print(f"  VRAM after load: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    # LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Datasets
    train_file = data_dir / f"train_{args.format}.jsonl"
    val_file = data_dir / f"val_{args.format}.jsonl"

    console.print("[bold]Loading data:[/bold]")
    console.print(f"  Train: {train_file}")
    console.print(f"  Val: {val_file}")

    train_ds = ChatDataset(
        str(train_file), tokenizer, args.max_length, args.format, args.max_samples,
    )
    val_ds = ChatDataset(
        str(val_file), tokenizer, args.max_length, args.format,
        max_samples=min(500, args.max_samples) if args.max_samples else None,
    )

    console.print(f"  Train samples: {len(train_ds)}")
    console.print(f"  Val samples: {len(val_ds)}")

    # Effective batch size
    effective_bs = args.batch_size * args.grad_accum
    steps_per_epoch = math.ceil(len(train_ds) / effective_bs)
    total_steps = steps_per_epoch * args.epochs
    console.print(f"  Effective batch size: {effective_bs}")
    console.print(f"  Steps/epoch: {steps_per_epoch}, Total steps: {total_steps}")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=not args.no_early_stopping,
        metric_for_best_model="eval_loss" if not args.no_early_stopping else None,
        greater_is_better=False if not args.no_early_stopping else None,
        bf16=True,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer, pad_to_multiple_of=8, padding=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )

    console.print("\n[bold]Starting training...[/bold]")
    trainer.train()

    # Save adapter
    model.save_pretrained(str(output_dir / "adapter"))
    tokenizer.save_pretrained(str(output_dir / "adapter"))

    # Save config for reproducibility
    config = {
        "model": args.model,
        "format": args.format,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "effective_batch_size": effective_bs,
        "max_length": args.max_length,
        "warmup_ratio": args.warmup_ratio,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    with open(output_dir / "training_config.json", "w") as f:
        json.dump(config, f, indent=2)

    console.print(f"\n[green]Training complete! Adapter saved to {output_dir / 'adapter'}[/green]")

    # Print final metrics
    metrics = trainer.state.log_history
    train_losses = [m["loss"] for m in metrics if "loss" in m and "eval_loss" not in m]
    eval_losses = [m["eval_loss"] for m in metrics if "eval_loss" in m]
    if train_losses:
        console.print(f"  Final train loss: {train_losses[-1]:.4f}")
    if eval_losses:
        console.print(f"  Best eval loss: {min(eval_losses):.4f}")


if __name__ == "__main__":
    main()
