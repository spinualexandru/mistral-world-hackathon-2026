"""Generate natural language pose descriptions via Mistral API or local Ollama.

Cross-references RGBto3D (action labels) with 2Dto3D (3D keypoints),
computes pose features, calls an LLM to generate varied descriptions,
and caches results to JSONL for reuse.

Usage:
    # Mistral API
    export MISTRAL_API_KEY=...
    uv run main.py generate-descriptions --max-samples 5000

    # Local Ollama (no API key needed)
    uv run main.py generate-descriptions --ollama --max-samples 5000
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from config import (
    H3WB_RGB3D_JSON,
    H3WB_TRAIN_JSON,
    NUM_JOINTS,
    TEXT3D_DESC_MODEL,
    TEXT3D_DESCRIPTIONS_CACHE,
)
from pose_features import extract_pose_features, format_pose_features
from utils import normalize_3d

# ---------------------------------------------------------------------------
# Action label extraction
# ---------------------------------------------------------------------------

_ACTION_RE = re.compile(r"S\d+/Images/(.+?)\s+\d+\.")


def extract_action(image_path: str) -> str | None:
    """Extract action label from image_path like 'S5/Images/Directions 1.60457274/...'."""
    m = _ACTION_RE.match(image_path)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_samples(
    max_samples: int | None = None,
) -> list[dict]:
    """Load matched samples from RGBto3D (actions) and 2Dto3D (keypoints).

    Returns list of dicts with: sample_id, action, kp3d_norm, pose_features_text.
    """
    print(f"Loading {H3WB_RGB3D_JSON}...")
    with open(H3WB_RGB3D_JSON) as f:
        rgb_data = json.load(f)

    print(f"Loading {H3WB_TRAIN_JSON}...")
    with open(H3WB_TRAIN_JSON) as f:
        kp_data = json.load(f)

    samples = []
    n_skipped = 0

    for sample_id, rgb_sample in rgb_data.items():
        if sample_id not in kp_data:
            n_skipped += 1
            continue

        action = extract_action(rgb_sample.get("image_path", ""))
        if action is None:
            n_skipped += 1
            continue

        kp_sample = kp_data[sample_id]
        kp3d_dict = kp_sample.get("keypoints_3d", {})
        if len(kp3d_dict) < NUM_JOINTS:
            n_skipped += 1
            continue

        # Parse 3D keypoints
        kp3d = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
        for j in range(NUM_JOINTS):
            j_str = str(j)
            kp3d[j, 0] = kp3d_dict[j_str]["x"]
            kp3d[j, 1] = kp3d_dict[j_str]["y"]
            kp3d[j, 2] = kp3d_dict[j_str]["z"]

        # Normalize
        kp3d_norm, _, _ = normalize_3d(kp3d)

        # Extract pose features
        features = extract_pose_features(kp3d_norm)
        features_text = format_pose_features(features)

        samples.append({
            "sample_id": sample_id,
            "action": action,
            "pose_features_text": features_text,
        })

        if max_samples and len(samples) >= max_samples:
            break

    print(f"  Loaded {len(samples)} samples ({n_skipped} skipped).")
    return samples


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------


def load_cache(cache_path: Path) -> dict[str, dict]:
    """Load existing descriptions cache. Returns dict of sample_id -> record."""
    if not cache_path.exists():
        return {}
    cache = {}
    with open(cache_path) as f:
        for line in f:
            rec = json.loads(line)
            cache[rec["sample_id"]] = rec
    return cache


def append_to_cache(cache_path: Path, records: list[dict]) -> None:
    """Append records to cache JSONL file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Mistral API description generation
# ---------------------------------------------------------------------------

DESC_SYSTEM_PROMPT = (
    "You are a creative writer generating natural language descriptions of "
    "human poses for a training dataset. Generate a single, varied, "
    "natural-sounding description of the pose. Be specific about body "
    "positioning. Vary your language — don't always start with 'A person'."
)

DESC_USER_TEMPLATE = """\
Action category: {action}

Pose details:
{pose_features}

Write a concise natural language description (1-2 sentences) of this \
person's pose. Be specific about limb positions when they're notable. \
Do NOT mention bin indices, coordinates, angles, or degrees."""


def generate_one(client, model: str, action: str, pose_features_text: str) -> str:
    """Generate a single description via Mistral API."""
    messages = [
        {"role": "system", "content": DESC_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": DESC_USER_TEMPLATE.format(
                action=action, pose_features=pose_features_text
            ),
        },
    ]
    resp = client.chat.complete(model=model, messages=messages, max_tokens=100)
    return resp.choices[0].message.content.strip()


def generate_one_ollama(
    ollama_url: str, model: str, action: str, pose_features_text: str
) -> str:
    """Generate a single description via local Ollama."""
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": DESC_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": DESC_USER_TEMPLATE.format(
                    action=action, pose_features=pose_features_text
                ),
            },
        ],
        "stream": False,
        "options": {"num_predict": 100},
    }).encode()
    req = urllib.request.Request(
        f"{ollama_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["message"]["content"].strip()


def generate_descriptions(
    samples: list[dict],
    model: str = TEXT3D_DESC_MODEL,
    cache_path: Path = TEXT3D_DESCRIPTIONS_CACHE,
    batch_size: int = 50,
    delay: float = 0.0,
    ollama: bool = False,
    ollama_url: str = "http://localhost:11434",
) -> dict[str, dict]:
    """Generate descriptions for all samples, with caching and progress."""
    if ollama:
        client = None
        backend = f"Ollama ({ollama_url}, model={model})"
    else:
        from mistralai import Mistral
        client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
        backend = f"Mistral API (model={model})"

    print(f"  Backend: {backend}")

    # Load existing cache
    cache = load_cache(cache_path)
    print(f"  Cache has {len(cache)} existing descriptions.")

    # Filter to samples not yet in cache
    todo = [s for s in samples if s["sample_id"] not in cache]
    print(f"  {len(todo)} samples to generate (delay={delay}s between requests).")

    if not todo:
        return cache

    def _call(action: str, features: str) -> str:
        if ollama:
            return generate_one_ollama(ollama_url, model, action, features)
        return generate_one(client, model, action, features)

    batch = []
    retries = 0
    for i, sample in enumerate(todo):
        try:
            desc = _call(sample["action"], sample["pose_features_text"])
            retries = 0
        except Exception as e:
            err_str = str(e).lower()
            if "rate" in err_str or "429" in err_str or "limit" in err_str:
                wait = min(30 * (2 ** retries), 300)  # exponential backoff, max 5 min
                retries += 1
                print(f"  Rate limited on sample {sample['sample_id']}, waiting {wait}s...")
                time.sleep(wait)
                try:
                    desc = _call(sample["action"], sample["pose_features_text"])
                except Exception as e2:
                    print(f"  Retry also failed: {e2}")
                    continue
            else:
                print(f"  Error on sample {sample['sample_id']}: {e}")
                time.sleep(2)
                continue

        if delay > 0:
            time.sleep(delay)

        rec = {
            "sample_id": sample["sample_id"],
            "action": sample["action"],
            "description": desc,
        }
        batch.append(rec)
        cache[sample["sample_id"]] = rec

        if len(batch) >= batch_size:
            append_to_cache(cache_path, batch)
            print(f"  Progress: {i + 1}/{len(todo)} ({len(cache)} total cached)")
            batch = []

    # Flush remaining
    if batch:
        append_to_cache(cache_path, batch)
        print(f"  Done: {len(cache)} total cached.")

    return cache


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate natural language pose descriptions via Mistral API"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of samples to process",
    )
    parser.add_argument(
        "--model",
        default=TEXT3D_DESC_MODEL,
        help=f"Mistral model for descriptions (default: {TEXT3D_DESC_MODEL})",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=TEXT3D_DESCRIPTIONS_CACHE,
        help="Path to descriptions cache JSONL",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Flush cache every N descriptions",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds between API requests (default: 0, no delay)",
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Use local Ollama instead of Mistral API",
    )
    parser.add_argument(
        "--ollama-model",
        default="ministral-3:8b",
        help="Ollama model name (default: ministral-3:8b)",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load data and show samples without calling API",
    )
    args = parser.parse_args()

    if not H3WB_RGB3D_JSON.exists():
        print(f"ERROR: RGBto3D file not found: {H3WB_RGB3D_JSON}")
        print("Run download_data.py first.")
        sys.exit(1)

    if not args.dry_run and not args.ollama and not os.environ.get("MISTRAL_API_KEY"):
        print("ERROR: MISTRAL_API_KEY environment variable required (or use --ollama).")
        sys.exit(1)

    # Load and process samples
    samples = load_samples(max_samples=args.max_samples)

    if args.dry_run:
        print("\n--- Dry run: sample features ---")
        for s in samples[:5]:
            print(f"\nSample {s['sample_id']} — Action: {s['action']}")
            print(s["pose_features_text"])
        return

    # Generate descriptions
    model = args.ollama_model if args.ollama else args.model
    cache = generate_descriptions(
        samples,
        model=model,
        cache_path=args.cache,
        batch_size=args.batch_size,
        delay=args.delay,
        ollama=args.ollama,
        ollama_url=args.ollama_url,
    )

    # Print summary
    print(f"\nTotal descriptions cached: {len(cache)}")
    print("\n--- Sample descriptions ---")
    for rec in list(cache.values())[:5]:
        print(f"  [{rec['action']}] {rec['description']}")


if __name__ == "__main__":
    main()
