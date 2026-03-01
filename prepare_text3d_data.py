"""Convert cached pose descriptions + 3D keypoints to JSONL conversation format.

Reads the descriptions cache (from generate_descriptions.py) and pairs each
description with its normalized 3D keypoints to produce train/val/test JSONL.

Usage:
    uv run main.py prepare-text3d [--max-samples N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from config import (
    H3WB_TRAIN_JSON,
    NUM_JOINTS,
    TEXT3D_DESCRIPTIONS_CACHE,
    TEXT3D_JSONL_DIR,
    TEXT3D_TEST_JSONL,
    TEXT3D_TRAIN_JSONL,
    TEXT3D_VAL_JSONL,
    TRAIN_RATIO,
    VAL_RATIO,
)
from utils import build_text3d_conversation, normalize_3d


def load_descriptions(cache_path: Path) -> dict[str, str]:
    """Load sample_id -> description from cache JSONL."""
    descriptions = {}
    with open(cache_path) as f:
        for line in f:
            rec = json.loads(line)
            descriptions[rec["sample_id"]] = rec["description"]
    return descriptions


def load_keypoints(json_path: Path, sample_ids: set[str]) -> dict[str, np.ndarray]:
    """Load 3D keypoints for given sample IDs."""
    print(f"Loading keypoints from {json_path}...")
    with open(json_path) as f:
        data = json.load(f)

    keypoints = {}
    for sample_id in sample_ids:
        if sample_id not in data:
            continue
        kp3d_dict = data[sample_id].get("keypoints_3d", {})
        if len(kp3d_dict) < NUM_JOINTS:
            continue

        kp3d = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        for j in range(NUM_JOINTS):
            j_str = str(j)
            kp3d[j, 0] = kp3d_dict[j_str]["x"]
            kp3d[j, 1] = kp3d_dict[j_str]["y"]
            kp3d[j, 2] = kp3d_dict[j_str]["z"]

        keypoints[sample_id] = kp3d

    print(f"  Loaded {len(keypoints)} keypoint sets.")
    return keypoints


def write_jsonl(data: list[dict], path: Path) -> None:
    """Write list of dicts to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    print(f"  Wrote {len(data)} samples to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert cached descriptions + 3D keypoints to text3d JSONL"
    )
    parser.add_argument(
        "--descriptions-cache",
        type=Path,
        default=TEXT3D_DESCRIPTIONS_CACHE,
        help=f"Path to descriptions cache (default: {TEXT3D_DESCRIPTIONS_CACHE})",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit total samples",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for splitting"
    )
    args = parser.parse_args()

    if not args.descriptions_cache.exists():
        print(f"ERROR: Descriptions cache not found: {args.descriptions_cache}")
        print("Run generate_descriptions.py first.")
        sys.exit(1)

    # Load descriptions
    print(f"Loading descriptions from {args.descriptions_cache}...")
    descriptions = load_descriptions(args.descriptions_cache)
    print(f"  {len(descriptions)} descriptions loaded.")

    # Load matching 3D keypoints
    keypoints = load_keypoints(H3WB_TRAIN_JSON, set(descriptions.keys()))

    # Build conversations for samples that have both description and keypoints
    matched_ids = sorted(set(descriptions.keys()) & set(keypoints.keys()))
    print(f"  {len(matched_ids)} samples with both description and keypoints.")

    if args.max_samples and args.max_samples < len(matched_ids):
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(len(matched_ids), args.max_samples, replace=False)
        matched_ids = [matched_ids[i] for i in sorted(indices)]
        print(f"  Subsampled to {len(matched_ids)} samples.")

    print("Building conversations...")
    conversations = []
    for sid in matched_ids:
        kp3d_norm, _, _ = normalize_3d(keypoints[sid])
        conv = build_text3d_conversation(descriptions[sid], kp3d_norm)
        conversations.append(conv)

    # Split
    rng = np.random.default_rng(args.seed)
    n = len(conversations)
    perm = rng.permutation(n)

    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_data = [conversations[perm[i]] for i in range(n_train)]
    val_data = [conversations[perm[i]] for i in range(n_train, n_train + n_val)]
    test_data = [conversations[perm[i]] for i in range(n_train + n_val, n)]

    print(f"\nSplit: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

    # Write JSONL
    TEXT3D_JSONL_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_data, TEXT3D_TRAIN_JSONL)
    write_jsonl(val_data, TEXT3D_VAL_JSONL)
    write_jsonl(test_data, TEXT3D_TEST_JSONL)

    # Print samples
    print("\n--- Sample conversation (first train example) ---")
    sample = train_data[0]
    user_msg = sample["messages"][1]["content"]
    asst_msg = sample["messages"][2]["content"]
    print(f"USER: {user_msg}")
    print(f"ASSISTANT (first 5 lines):")
    for line in asst_msg.splitlines()[:5]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
