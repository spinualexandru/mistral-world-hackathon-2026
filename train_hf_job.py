"""Submit fine-tuning as a HuggingFace Job (runs on HF's GPUs).

Usage:
    # 1. Upload dataset to HF Hub first
    uv run main.py train-hub --upload-only --output-repo USER/pose3d-ministral-3b

    # 2. Submit the remote training job
    uv run main.py train-hub --output-repo USER/pose3d-ministral-3b
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from config import (
    HF_BATCH_SIZE,
    HF_GRADIENT_ACCUMULATION_STEPS,
    HF_LEARNING_RATE,
    HF_LORA_ALPHA,
    HF_LORA_RANK,
    HF_MAX_SEQ_LENGTH,
    HF_MODEL_NAME,
    HF_NUM_EPOCHS,
    TRAIN_JSONL,
    VAL_JSONL,
)

# ---------------------------------------------------------------------------
# The training script that runs REMOTELY on HF infrastructure
# ---------------------------------------------------------------------------
REMOTE_TRAIN_SCRIPT = '''#!/usr/bin/env python3
"""Remote training script — runs on HF Jobs infrastructure."""
import os, json, sys

def main():
    args = json.loads(os.environ["TRAIN_ARGS"])

    from unsloth import FastVisionModel, is_bf16_supported
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    model_name = args["model"]
    dataset_repo = args["dataset_repo"]
    output_repo = args["output_repo"]

    print(f"Loading model: {model_name}")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name,
        load_in_4bit=args.get("load_in_4bit", False),
        use_gradient_checkpointing="unsloth",
    )

    # Patch sliding_window for Ministral 3
    lm_config = model.model.language_model.config
    if getattr(lm_config, "sliding_window", None) is None:
        lm_config.sliding_window = 4096

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.get("lora_rank", 16),
        lora_alpha=args.get("lora_alpha", 32),
        lora_dropout=0,
        bias="none",
        random_state=3407,
        use_rslora=False,
    )

    print(f"Loading dataset: {dataset_repo}")
    ds = load_dataset(dataset_repo)
    train_dataset = ds["train"]
    val_dataset = ds.get("validation")
    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset) if val_dataset else 0}")

    # W&B setup
    wandb_key = os.environ.get("WANDB_API_KEY")
    if wandb_key:
        os.environ["WANDB_PROJECT"] = "mistral-pose3d"
        report_to = "wandb"
        print("  W&B integration enabled.")
    else:
        report_to = "none"

    training_args = SFTConfig(
        output_dir="./output",
        num_train_epochs=args.get("epochs", 3),
        per_device_train_batch_size=args.get("batch_size", 4),
        gradient_accumulation_steps=args.get("gradient_accumulation_steps", 4),
        learning_rate=args.get("lr", 2e-4),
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
        max_length=args.get("max_seq_length", 4096),
        report_to=report_to,
        run_name="pose3d-ministral-lora",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        seed=3407,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
    )

    print("Starting training...")
    trainer.train()

    print(f"Pushing model to {output_repo}...")
    model.push_to_hub(output_repo, private=True)
    tokenizer.push_to_hub(output_repo, private=True)
    print(f"Done! Model at: https://huggingface.co/{output_repo}")

if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Local functions — upload dataset and submit the job
# ---------------------------------------------------------------------------


def upload_dataset(
    train_path: Path,
    val_path: Path | None,
    repo_id: str,
    private: bool = True,
) -> str:
    """Upload JSONL splits to HF Hub as a dataset repo."""
    from datasets import Dataset, DatasetDict

    def load_jsonl(p):
        with open(p) as f:
            return [json.loads(line) for line in f]

    print(f"Uploading dataset to {repo_id}...")
    train_data = Dataset.from_list(load_jsonl(train_path))
    splits = {"train": train_data}
    if val_path and val_path.exists():
        splits["validation"] = Dataset.from_list(load_jsonl(val_path))

    ds = DatasetDict(splits)
    ds.push_to_hub(repo_id, private=private)
    print(f"  Dataset uploaded: https://huggingface.co/datasets/{repo_id}")
    return repo_id


def submit_job(args, dataset_repo: str) -> None:
    """Submit training as an HF Job via `hf jobs uv run`."""
    hf_cli = shutil.which("hf")
    if hf_cli is None:
        print("ERROR: `hf` CLI not found. Install it with:")
        print("  curl -LsSf https://hf.co/cli/install.sh | bash")
        print("  # or: uv tool install hf")
        sys.exit(1)

    # Write the remote script to a temp file
    script_path = Path("_remote_train.py")
    script_path.write_text(REMOTE_TRAIN_SCRIPT)

    # Build the args JSON to pass via env var
    train_args = {
        "model": args.model,
        "dataset_repo": dataset_repo,
        "output_repo": args.output_repo,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "max_seq_length": args.max_seq_length,
        "gradient_accumulation_steps": HF_GRADIENT_ACCUMULATION_STEPS,
        "load_in_4bit": args.load_in_4bit,
    }

    flavor = args.flavor
    timeout = args.timeout

    cmd = [
        hf_cli, "jobs", "uv", "run",
        "--flavor", flavor,
        "--timeout", timeout,
    ]
    if args.detach:
        cmd.append("--detach")
    cmd += [
        "--with", "unsloth",
        "--with", "trl",
        "--with", "datasets",
        "--with", "wandb",
        "--env", f"TRAIN_ARGS={json.dumps(train_args)}",
        "--secrets-file", str(args.secrets_file),
        str(script_path),
    ]

    print(f"\nSubmitting HF Job:")
    print(f"  Flavor:  {flavor}")
    print(f"  Timeout: {timeout}")
    print(f"  Model:   {args.model}")
    print(f"  Dataset: {dataset_repo}")
    print(f"  Output:  {args.output_repo}")
    print(f"  Command: {' '.join(cmd)}")
    print()

    result = subprocess.run(cmd)

    # Clean up temp script
    script_path.unlink(missing_ok=True)

    sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="Submit fine-tuning as a HuggingFace Job (remote GPU)"
    )
    parser.add_argument(
        "--output-repo", required=True,
        help="HF Hub repo for the fine-tuned model (e.g. 'user/pose3d-ministral-3b')",
    )
    parser.add_argument(
        "--dataset-repo", default=None,
        help="Existing HF Hub dataset repo. If not set, uploads from local JSONL.",
    )
    parser.add_argument("--model", default=HF_MODEL_NAME)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--epochs", type=int, default=HF_NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=HF_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=HF_LEARNING_RATE)
    parser.add_argument("--lora-rank", type=int, default=HF_LORA_RANK)
    parser.add_argument("--lora-alpha", type=int, default=HF_LORA_ALPHA)
    parser.add_argument("--max-seq-length", type=int, default=HF_MAX_SEQ_LENGTH)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--flavor", default="a100-large",
        help="HF Job GPU flavor (default: a100-large). Options: t4-small, t4-medium, a10g-small, a10g-large, a100-large",
    )
    parser.add_argument(
        "--timeout", default="6h",
        help="Max job duration (default: 6h)",
    )
    parser.add_argument(
        "--secrets-file", default=".secrets",
        help="File with secret env vars (default: .secrets)",
    )
    parser.add_argument(
        "--detach", action="store_true",
        help="Submit the job and return immediately (don't stream logs)",
    )
    parser.add_argument(
        "--upload-only", action="store_true",
        help="Only upload dataset to HF Hub, don't submit job",
    )
    args = parser.parse_args()

    train_path = Path(args.train_file) if args.train_file else TRAIN_JSONL
    val_path = Path(args.val_file) if args.val_file else VAL_JSONL

    if not train_path.exists():
        print(f"ERROR: Training file not found: {train_path}")
        print("Run prepare_data.py first.")
        sys.exit(1)

    # Dataset repo target
    dataset_repo = args.dataset_repo or (args.output_repo + "-data")

    # --upload-only should always upload to the target repo (explicit or derived)
    if args.upload_only:
        upload_dataset(train_path, val_path, dataset_repo)
        print("Upload complete (--upload-only).")
        return

    # For training submission, auto-upload only when user did not provide a repo.
    if args.dataset_repo is None:
        upload_dataset(train_path, val_path, dataset_repo)

    # Submit remote job
    submit_job(args, dataset_repo)


if __name__ == "__main__":
    main()
