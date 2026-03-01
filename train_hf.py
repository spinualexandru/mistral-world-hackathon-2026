"""Fine-tune Ministral locally with Unsloth + LoRA + SFTTrainer.

Ministral 3 is architecturally a vision-language model, so we use
FastVisionModel but disable vision layer training for text-only SFT.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from unsloth import FastVisionModel, is_bf16_supported  # must be first
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth.trainer import UnslothVisionDataCollator

from config import (
    HF_BATCH_SIZE,
    HF_GRADIENT_ACCUMULATION_STEPS,
    HF_LEARNING_RATE,
    HF_LORA_ALPHA,
    HF_LORA_RANK,
    HF_MAX_SEQ_LENGTH,
    HF_MODEL_NAME,
    HF_NUM_EPOCHS,
    HF_OUTPUT_DIR,
    TRAIN_JSONL,
    VAL_JSONL,
)


def load_jsonl_dataset(path) -> Dataset:
    """Load a JSONL file into a HF Dataset."""
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return Dataset.from_list(records)


def format_chat(example, tokenizer):
    """Apply chat template to a conversation example."""
    return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune with Unsloth + LoRA")
    parser.add_argument("--model", default=HF_MODEL_NAME, help="Base model name/path")
    parser.add_argument("--train-file", default=None, help="Training JSONL path")
    parser.add_argument("--val-file", default=None, help="Validation JSONL path")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--epochs", type=int, default=HF_NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=HF_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=HF_LEARNING_RATE)
    parser.add_argument("--lora-rank", type=int, default=HF_LORA_RANK)
    parser.add_argument("--lora-alpha", type=int, default=HF_LORA_ALPHA)
    parser.add_argument("--max-seq-length", type=int, default=HF_MAX_SEQ_LENGTH)
    parser.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit quantization")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    args = parser.parse_args()

    train_path = Path(args.train_file) if args.train_file else TRAIN_JSONL
    val_path = Path(args.val_file) if args.val_file else VAL_JSONL
    output_dir = Path(args.output_dir) if args.output_dir else HF_OUTPUT_DIR

    if not train_path.exists():
        print(f"ERROR: Training file not found: {train_path}")
        print("Run prepare_data.py first.")
        return

    # W&B
    if not args.no_wandb and os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_PROJECT"] = "mistral-pose3d"
        report_to = "wandb"
    else:
        report_to = "none"

    # Load model + tokenizer via Unsloth (FastVisionModel for Ministral 3)
    print(f"Loading model: {args.model}")
    model, tokenizer = FastVisionModel.from_pretrained(
        args.model,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing="unsloth",
    )

    # Patch: Ministral language backbone needs sliding_window but Mistral3 config
    # ships it as null. The Ministral default is 4096.
    lm_config = model.model.language_model.config
    if getattr(lm_config, "sliding_window", None) is None:
        lm_config.sliding_window = 4096

    # Apply LoRA — freeze vision layers since we only do text
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        random_state=3407,
        use_rslora=False,
    )

    # Load datasets — keep raw messages format for the vision data collator
    print("Loading datasets...")
    train_dataset = load_jsonl_dataset(train_path)
    val_dataset = load_jsonl_dataset(val_path) if val_path.exists() else None

    print(f"  Train: {len(train_dataset)} samples")
    if val_dataset:
        print(f"  Val: {len(val_dataset)} samples")

    # Training config
    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=HF_GRADIENT_ACCUMULATION_STEPS,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch" if val_dataset else "no",
        load_best_model_at_end=True if val_dataset else False,
        metric_for_best_model="eval_loss",
        fp16=not is_bf16_supported(),
        bf16=is_bf16_supported(),
        optim="adamw_8bit",
        weight_decay=0.001,
        max_length=args.max_seq_length,
        report_to=report_to,
        run_name="pose3d-ministral-lora",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        seed=3407,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
    )

    print("\nStarting training...")
    trainer.train()

    # Save LoRA adapters
    print(f"\nSaving model to {output_dir}")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print("Done!")


if __name__ == "__main__":
    main()
