"""Evaluate fine-tuned model: run inference, compute MPJPE metrics, compare to base model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from config import (
    BASE_MODEL_EVAL_SAMPLES,
    BODY_PART_GROUPS,
    COORD_MAX,
    COORD_MIN,
    HF_MODEL_NAME,
    MISTRAL_MODEL,
    SYSTEM_PROMPT,
    TEST_JSONL,
)
from utils import (
    dequantize_array,
    mpjpe,
    pa_mpjpe,
    parse_3d_output,
    per_body_part_mpjpe,
)


def load_test_data(path: Path, max_samples: int | None = None) -> list[dict]:
    """Load test JSONL and extract user prompts + ground truth bin arrays."""
    samples = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            messages = rec["messages"]
            user_content = messages[1]["content"]
            assistant_content = messages[2]["content"]

            # Parse ground-truth 3D bins from the assistant response
            gt_bins = parse_3d_output(assistant_content)
            if gt_bins is None:
                continue

            samples.append({
                "user_content": user_content,
                "gt_bins": gt_bins,
                "gt_text": assistant_content,
            })

            if max_samples and len(samples) >= max_samples:
                break
    return samples


# -------------------------------------------------------------------------
# Inference backends
# -------------------------------------------------------------------------


def inference_mistral_api(
    samples: list[dict],
    model: str,
    batch_size: int = 1,
) -> list[str]:
    """Run inference via Mistral API."""
    from mistralai import Mistral

    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    results = []

    for i, s in enumerate(samples):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": s["user_content"]},
        ]
        resp = client.chat.complete(model=model, messages=messages, max_tokens=4096)
        text = resp.choices[0].message.content
        results.append(text)

        if (i + 1) % 10 == 0:
            print(f"  Inference: {i + 1}/{len(samples)}")

    return results


def inference_hf_local(
    samples: list[dict],
    model_path: str,
    batch_size: int = 1,
) -> list[str]:
    """Run inference with a local model via Unsloth (LoRA adapter)."""
    from unsloth import FastVisionModel

    print(f"Loading model from {model_path}...")
    model, processor = FastVisionModel.from_pretrained(
        model_path,
        load_in_4bit=True,
    )
    FastVisionModel.for_inference(model)

    # FastVisionModel returns a processor for vision models — extract the
    # inner tokenizer for text-only inference.
    tokenizer = getattr(processor, "tokenizer", processor)

    results = []
    for i, s in enumerate(samples):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": s["user_content"]},
        ]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=1200,
            do_sample=False,
        )

        # Decode only the generated part
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True)
        results.append(text)

        if (i + 1) % 10 == 0:
            print(f"  Inference: {i + 1}/{len(samples)}")

    return results


# -------------------------------------------------------------------------
# Metrics computation
# -------------------------------------------------------------------------


def compute_metrics(
    samples: list[dict],
    predictions: list[str],
) -> dict:
    """Compute MPJPE and related metrics from predictions."""
    all_mpjpe = []
    all_pa_mpjpe = []
    all_per_part = {k: [] for k in BODY_PART_GROUPS}
    n_parse_fail = 0

    for s, pred_text in zip(samples, predictions):
        pred_bins = parse_3d_output(pred_text)
        if pred_bins is None:
            n_parse_fail += 1
            continue

        # Dequantize to normalized coords
        pred_3d = dequantize_array(pred_bins, vmin=COORD_MIN, vmax=COORD_MAX)
        gt_3d = dequantize_array(s["gt_bins"], vmin=COORD_MIN, vmax=COORD_MAX)

        all_mpjpe.append(mpjpe(pred_3d, gt_3d))
        all_pa_mpjpe.append(pa_mpjpe(pred_3d, gt_3d))

        per_part = per_body_part_mpjpe(pred_3d, gt_3d)
        for k, v in per_part.items():
            all_per_part[k].append(v)

    results = {
        "n_samples": len(samples),
        "n_parsed": len(all_mpjpe),
        "n_parse_failures": n_parse_fail,
        "parse_rate": len(all_mpjpe) / len(samples) if samples else 0,
    }

    if all_mpjpe:
        results["mpjpe_mean"] = float(np.mean(all_mpjpe))
        results["mpjpe_median"] = float(np.median(all_mpjpe))
        results["mpjpe_std"] = float(np.std(all_mpjpe))
        results["pa_mpjpe_mean"] = float(np.mean(all_pa_mpjpe))

        for k, vals in all_per_part.items():
            if vals:
                results[f"mpjpe_{k}"] = float(np.mean(vals))

    return results


def print_metrics(metrics: dict, label: str = "") -> None:
    """Pretty-print metrics."""
    if label:
        print(f"\n{'=' * 60}")
        print(f"  {label}")
        print(f"{'=' * 60}")

    print(f"  Samples: {metrics['n_samples']} | Parsed: {metrics['n_parsed']} | "
          f"Parse failures: {metrics['n_parse_failures']} ({metrics['parse_rate']:.1%} success)")

    if "mpjpe_mean" in metrics:
        print(f"  MPJPE:      {metrics['mpjpe_mean']:.4f} (median: {metrics['mpjpe_median']:.4f}, std: {metrics['mpjpe_std']:.4f})")
        print(f"  PA-MPJPE:   {metrics['pa_mpjpe_mean']:.4f}")
        print(f"  Per-part:")
        for part in BODY_PART_GROUPS:
            key = f"mpjpe_{part}"
            if key in metrics:
                print(f"    {part:12s}: {metrics[key]:.4f}")
    else:
        print("  No valid predictions to compute metrics.")


def print_qualitative(samples, predictions, n=3):
    """Print qualitative examples comparing GT and predictions."""
    print(f"\n{'=' * 60}")
    print(f"  Qualitative Examples (first {n})")
    print(f"{'=' * 60}")

    for i in range(min(n, len(samples))):
        print(f"\n--- Example {i + 1} ---")
        gt_lines = samples[i]["gt_text"].splitlines()[:5]
        pred_lines = predictions[i].splitlines()[:5]

        print("  Ground truth (first 5 joints):")
        for line in gt_lines:
            print(f"    {line}")
        print("  Prediction (first 5 joints):")
        for line in pred_lines:
            print(f"    {line}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned pose model")
    parser.add_argument(
        "--backend",
        choices=["mistral-api", "hf-local"],
        required=True,
        help="Inference backend",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name/path (Mistral API model ID or HF model path)",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=TEST_JSONL,
        help="Test JSONL file",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of test samples",
    )
    parser.add_argument(
        "--compare-base",
        action="store_true",
        help="Also evaluate the base model for comparison",
    )
    parser.add_argument(
        "--base-model",
        default=MISTRAL_MODEL,
        help="Base model name for comparison",
    )
    parser.add_argument(
        "--base-samples",
        type=int,
        default=BASE_MODEL_EVAL_SAMPLES,
        help="Number of samples for base model eval",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save metrics to JSON file",
    )
    args = parser.parse_args()

    if not args.test_file.exists():
        print(f"ERROR: Test file not found: {args.test_file}")
        print("Run prepare_data.py first.")
        sys.exit(1)

    # Load test data
    print(f"Loading test data from {args.test_file}...")
    samples = load_test_data(args.test_file, args.max_samples)
    print(f"  Loaded {len(samples)} test samples.")

    # Run inference on fine-tuned model
    print(f"\nRunning inference with fine-tuned model: {args.model}")
    if args.backend == "mistral-api":
        predictions = inference_mistral_api(samples, args.model)
    else:
        predictions = inference_hf_local(samples, args.model)

    # Compute metrics
    ft_metrics = compute_metrics(samples, predictions)
    print_metrics(ft_metrics, label="Fine-tuned Model")
    print_qualitative(samples, predictions)

    all_results = {"fine_tuned": ft_metrics}

    # Base model comparison
    if args.compare_base:
        base_model = args.base_model
        if args.backend == "hf-local" and base_model == MISTRAL_MODEL:
            base_model = HF_MODEL_NAME
            print(f"  (Using HF base model: {base_model})")

        base_samples = samples[: args.base_samples]
        print(f"\nRunning base model comparison ({len(base_samples)} samples)...")

        if args.backend == "mistral-api":
            base_preds = inference_mistral_api(base_samples, base_model)
        else:
            base_preds = inference_hf_local(base_samples, base_model)

        base_metrics = compute_metrics(base_samples, base_preds)
        print_metrics(base_metrics, label="Base Model (not fine-tuned)")
        all_results["base_model"] = base_metrics

        # Summary comparison
        print(f"\n{'=' * 60}")
        print("  COMPARISON SUMMARY")
        print(f"{'=' * 60}")
        if "mpjpe_mean" in ft_metrics and "mpjpe_mean" in base_metrics:
            print(f"  Base MPJPE:       {base_metrics['mpjpe_mean']:.4f}")
            print(f"  Fine-tuned MPJPE: {ft_metrics['mpjpe_mean']:.4f}")
            improvement = base_metrics["mpjpe_mean"] - ft_metrics["mpjpe_mean"]
            print(f"  Improvement:      {improvement:.4f} ({improvement / base_metrics['mpjpe_mean'] * 100:.1f}%)")

    # Save results
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nMetrics saved to {args.output}")


if __name__ == "__main__":
    main()
