"""Compare multiple LoRA models side-by-side on the same test samples.

Each model is evaluated in a separate subprocess to ensure clean GPU state
between runs (avoids CUDA memory corruption / SIGSEGV).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from config import BODY_PART_GROUPS, TEST_JSONL


def _eval_single_model(
    model_path: str,
    test_file: str,
    max_samples: int,
) -> dict:
    """Run evaluate.py for a single model in a subprocess, return metrics dict."""
    cmd = [
        sys.executable, "-c",
        "import json, sys\n"
        "from pathlib import Path\n"
        "from evaluate import compute_metrics, inference_hf_local, load_test_data\n"
        f"samples = load_test_data(Path({test_file!r}), {max_samples!r})\n"
        f"preds = inference_hf_local(samples, {model_path!r})\n"
        "metrics = compute_metrics(samples, preds)\n"
        "print('\\n__METRICS_JSON__')\n"
        "print(json.dumps(metrics))\n"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Forward stderr (progress messages, warnings)
    if result.stderr:
        sys.stderr.write(result.stderr)

    if result.returncode != 0:
        # Print stdout too — may contain partial output or error info
        if result.stdout:
            print(result.stdout)
        raise RuntimeError(
            f"Evaluation of {model_path} failed (exit code {result.returncode})"
        )

    # Extract metrics JSON from stdout
    stdout = result.stdout
    marker = "__METRICS_JSON__"
    if marker not in stdout:
        print(stdout)
        raise RuntimeError(f"No metrics output from evaluation of {model_path}")

    json_line = stdout.split(marker)[-1].strip().splitlines()[0]
    return json.loads(json_line)


def print_comparison_table(all_results: dict[str, dict]) -> None:
    """Print a side-by-side comparison table of all models."""
    names = list(all_results.keys())
    col_w = max(16, *(len(n) for n in names))

    header = f"{'Metric':<20s}" + "".join(f"{n:>{col_w}s}" for n in names)
    sep = "-" * len(header)

    print(f"\n{sep}")
    print(header)
    print(sep)

    rows = [
        ("Parse rate", "parse_rate", ".1%"),
        ("Parsed / Total", None, None),  # special
        ("MPJPE (mean)", "mpjpe_mean", ".4f"),
        ("MPJPE (median)", "mpjpe_median", ".4f"),
        ("MPJPE (std)", "mpjpe_std", ".4f"),
        ("PA-MPJPE", "pa_mpjpe_mean", ".4f"),
    ]
    for part in BODY_PART_GROUPS:
        rows.append((f"  {part}", f"mpjpe_{part}", ".4f"))

    for label, key, fmt in rows:
        if key is None:
            vals = []
            for name in names:
                m = all_results[name]
                vals.append(f"{m['n_parsed']}/{m['n_samples']}")
            line = f"{label:<20s}" + "".join(f"{v:>{col_w}s}" for v in vals)
        else:
            vals = []
            for name in names:
                v = all_results[name].get(key)
                vals.append(f"{v:{fmt}}" if v is not None else "—")
            line = f"{label:<20s}" + "".join(f"{v:>{col_w}s}" for v in vals)
        print(line)

    # Best model highlight
    mpjpe_vals = {n: all_results[n].get("mpjpe_mean") for n in names}
    valid = {n: v for n, v in mpjpe_vals.items() if v is not None}
    if len(valid) > 1:
        best = min(valid, key=lambda n: valid[n])
        print(sep)
        print(f"  Best MPJPE: {best} ({valid[best]:.4f})")

    print(sep)


def main():
    parser = argparse.ArgumentParser(
        description="Compare multiple LoRA models on the same test set",
    )
    parser.add_argument(
        "models",
        nargs="+",
        help="Paths to LoRA adapter directories to compare",
    )
    parser.add_argument(
        "--max-samples", "-n",
        type=int,
        default=50,
        help="Number of test samples to evaluate (default: 50)",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=TEST_JSONL,
        help="Test JSONL file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save results to JSON file",
    )
    args = parser.parse_args()

    if not args.test_file.exists():
        print(f"ERROR: Test file not found: {args.test_file}")
        print("Run prepare_data.py first.")
        sys.exit(1)

    # Evaluate each model in its own subprocess (clean GPU state each time)
    all_results = {}
    for model_path in args.models:
        name = Path(model_path).name
        print(f"{'=' * 60}")
        print(f"  Evaluating: {name}")
        print(f"  Path: {model_path}")
        print(f"{'=' * 60}")

        metrics = _eval_single_model(
            model_path, str(args.test_file), args.max_samples,
        )
        all_results[name] = metrics

        print(f"  MPJPE: {metrics.get('mpjpe_mean', 'N/A')}")
        print(f"  Parse rate: {metrics['parse_rate']:.1%}")
        print()

    # Print comparison
    print_comparison_table(all_results)

    # Save
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
