"""Convert H3WB JSON annotations to JSONL conversation format.

Reads the 2Dto3D_train.json file, normalizes 2D and 3D coordinates,
quantizes to discrete bins, and writes train/val/test JSONL splits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from config import (
    H3WB_TRAIN_JSON,
    JSONL_DIR,
    NUM_JOINTS,
    PREPARE_MAX_SAMPLES_2D,
    TRAIN_JSONL,
    TRAIN_RATIO,
    VAL_JSONL,
    TEST_JSONL,
    VAL_RATIO,
)
from utils import build_conversation, normalize_2d, normalize_3d


def load_h3wb_json(json_path: Path) -> list[dict]:
    """Load H3WB JSON and return list of (kp2d, kp3d) arrays."""
    print(f"Loading {json_path}...")
    with open(json_path) as f:
        data = json.load(f)

    samples = []
    n_skipped = 0
    for sample_id, sample in data.items():
        kp2d_dict = sample.get("keypoints_2d", {})
        kp3d_dict = sample.get("keypoints_3d", {})

        if len(kp2d_dict) < NUM_JOINTS or len(kp3d_dict) < NUM_JOINTS:
            n_skipped += 1
            continue

        # Convert dict-of-dicts to arrays
        kp2d = np.zeros((NUM_JOINTS, 2), dtype=np.float64)
        kp3d = np.zeros((NUM_JOINTS, 3), dtype=np.float64)

        for j in range(NUM_JOINTS):
            j_str = str(j)
            kp2d[j, 0] = kp2d_dict[j_str]["x"]
            kp2d[j, 1] = kp2d_dict[j_str]["y"]
            kp3d[j, 0] = kp3d_dict[j_str]["x"]
            kp3d[j, 1] = kp3d_dict[j_str]["y"]
            kp3d[j, 2] = kp3d_dict[j_str]["z"]

        samples.append({"kp2d": kp2d, "kp3d": kp3d})

    print(f"  Loaded {len(samples)} samples ({n_skipped} skipped).")
    return samples


def process_samples(
    samples: list[dict],
) -> list[dict]:
    """Normalize and convert samples to conversation dicts."""
    conversations = []
    for s in samples:
        kp2d_norm = normalize_2d(s["kp2d"])
        kp3d_norm, _, _ = normalize_3d(s["kp3d"])
        conv = build_conversation(kp2d_norm, kp3d_norm)
        conversations.append(conv)
    return conversations


def write_jsonl(data: list[dict], path: Path) -> None:
    """Write list of dicts to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    print(f"  Wrote {len(data)} samples to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert H3WB JSON to JSONL conversation format"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=H3WB_TRAIN_JSON,
        help=f"Path to H3WB JSON file (default: {H3WB_TRAIN_JSON})",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=PREPARE_MAX_SAMPLES_2D,
        help=(
            "Limit total samples before split "
            f"(default: {PREPARE_MAX_SAMPLES_2D}; use --max-samples 0 for full dataset)"
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for splitting"
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input file not found: {args.input}")
        print("Run download_data.py first to fetch the H3WB dataset.")
        sys.exit(1)

    # Load raw data
    samples = load_h3wb_json(args.input)

    # Optionally limit
    if args.max_samples and args.max_samples > 0 and args.max_samples < len(samples):
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(len(samples), args.max_samples, replace=False)
        samples = [samples[i] for i in sorted(indices)]
        print(f"  Subsampled to {len(samples)} samples.")

    # Process (normalize + quantize + format)
    print("Processing samples...")
    conversations = process_samples(samples)

    # Split
    rng = np.random.default_rng(args.seed)
    n = len(conversations)
    perm = rng.permutation(n)

    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    train_data = [conversations[i] for i in sorted(train_idx)]
    val_data = [conversations[i] for i in sorted(val_idx)]
    test_data = [conversations[i] for i in sorted(test_idx)]

    print(f"\nSplit: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

    # Write JSONL files
    JSONL_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_data, TRAIN_JSONL)
    write_jsonl(val_data, VAL_JSONL)
    write_jsonl(test_data, TEST_JSONL)

    # Print a sample for inspection
    print("\n--- Sample conversation (first train example) ---")
    sample = train_data[0]
    user_msg = sample["messages"][1]["content"]
    asst_msg = sample["messages"][2]["content"]
    # Show first 5 lines of each
    print("USER (first 5 lines):")
    for line in user_msg.splitlines()[:6]:
        print(f"  {line}")
    print("ASSISTANT (first 5 lines):")
    for line in asst_msg.splitlines()[:5]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
