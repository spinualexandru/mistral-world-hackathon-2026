"""Fine-tune Ministral via the Mistral API."""

from __future__ import annotations

import argparse
import os
import time

from config import (
    MISTRAL_LEARNING_RATE,
    MISTRAL_MODEL,
    MISTRAL_SUFFIX,
    MISTRAL_TRAINING_STEPS,
    TRAIN_JSONL,
    VAL_JSONL,
)


def get_client():
    from mistralai import Mistral

    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY environment variable is required. "
            "Get one at https://console.mistral.ai/"
        )
    return Mistral(api_key=api_key)


def upload_file(client, path, purpose="fine-tune"):
    """Upload a JSONL file to Mistral."""
    print(f"Uploading {path}...")
    with open(path, "rb") as f:
        result = client.files.upload(file={"file_name": path.name, "content": f}, purpose=purpose)
    print(f"  File ID: {result.id}")
    return result


def create_job(client, train_file_id, val_file_id=None, args=None):
    """Create a fine-tuning job."""
    from mistralai.models import TrainingFile, WandbIntegration

    training_files = [TrainingFile(file_id=train_file_id)]
    validation_files = None
    if val_file_id:
        validation_files = [val_file_id]  # validation_files takes plain strings

    steps = args.steps if args else MISTRAL_TRAINING_STEPS
    lr = args.learning_rate if args else MISTRAL_LEARNING_RATE
    model = args.model if args else MISTRAL_MODEL
    suffix = args.suffix if args else MISTRAL_SUFFIX

    hyperparameters = {"training_steps": steps, "learning_rate": lr}

    params = {
        "model": model,
        "training_files": training_files,
        "hyperparameters": hyperparameters,
        "suffix": suffix,
        "auto_start": True,
    }
    if validation_files:
        params["validation_files"] = validation_files

    # W&B integration
    wandb_key = os.environ.get("WANDB_API_KEY")
    if wandb_key:
        params["integrations"] = [
            WandbIntegration(
                project="mistral-pose3d",
                api_key=wandb_key,
            )
        ]
        print("  W&B integration enabled.")

    print(f"Creating fine-tuning job: model={model}, steps={steps}, lr={lr}")
    job = client.fine_tuning.jobs.create(**params)
    print(f"  Job ID: {job.id}")
    print(f"  Status: {job.status}")
    return job


def poll_job(client, job_id, interval=30):
    """Poll until the job completes."""
    print(f"\nPolling job {job_id} every {interval}s...")
    while True:
        job = client.fine_tuning.jobs.get(job_id=job_id)
        status = job.status
        print(f"  [{time.strftime('%H:%M:%S')}] Status: {status}")

        if status in ("SUCCESS", "success"):
            print(f"\nJob completed! Fine-tuned model: {job.fine_tuned_model}")
            return job
        elif status in ("FAILED", "failed", "CANCELLED", "cancelled"):
            print(f"\nJob {status}.")
            if hasattr(job, "error") and job.error:
                print(f"  Error: {job.error}")
            return job

        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune via Mistral API")
    parser.add_argument(
        "--model", default=MISTRAL_MODEL, help=f"Base model (default: {MISTRAL_MODEL})"
    )
    parser.add_argument(
        "--steps", type=int, default=MISTRAL_TRAINING_STEPS, help="Training steps"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=MISTRAL_LEARNING_RATE, help="Learning rate"
    )
    parser.add_argument(
        "--suffix", default=MISTRAL_SUFFIX, help="Model suffix"
    )
    parser.add_argument(
        "--train-file", type=str, default=None, help="Path to train JSONL (default: from config)"
    )
    parser.add_argument(
        "--val-file", type=str, default=None, help="Path to val JSONL (default: from config)"
    )
    parser.add_argument(
        "--no-poll", action="store_true", help="Don't wait for job completion"
    )
    parser.add_argument(
        "--job-id", type=str, default=None, help="Resume polling an existing job"
    )
    args = parser.parse_args()

    client = get_client()

    # Resume polling existing job
    if args.job_id:
        poll_job(client, args.job_id)
        return

    from pathlib import Path
    train_path = Path(args.train_file) if args.train_file else TRAIN_JSONL
    val_path = Path(args.val_file) if args.val_file else VAL_JSONL

    if not train_path.exists():
        print(f"ERROR: Training file not found: {train_path}")
        print("Run prepare_data.py first.")
        return

    # Upload files
    train_file = upload_file(client, train_path)
    val_file = None
    if val_path.exists():
        val_file = upload_file(client, val_path)

    # Create job
    job = create_job(
        client,
        train_file.id,
        val_file.id if val_file else None,
        args,
    )

    # Poll
    if not args.no_poll:
        poll_job(client, job.id)
    else:
        print(f"\nJob submitted. Resume polling with: python train_mistral_api.py --job-id {job.id}")


if __name__ == "__main__":
    main()
