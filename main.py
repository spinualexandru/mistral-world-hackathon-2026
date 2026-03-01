"""CLI entrypoint for the 3D Whole-Body Pose Lifting project."""

from __future__ import annotations

import subprocess
import sys

COMMANDS = {
    "download": "download_data",
    "prepare": "prepare_data",
    "generate-descriptions": "generate_descriptions",
    "prepare-text3d": "prepare_text3d_data",
    "train-api": "train_mistral_api",
    "train-hf": "train_hf",
    "train-hub": "train_hf_job",
    "evaluate": "evaluate",
}

USAGE = """\
usage: uv run main.py <command> [options]

Mistral Hackathon 2026 — 3D Whole-Body Pose Lifting via LLM

commands:
  download               Download H3WB dataset
  prepare                Convert H3WB data to JSONL training format (2D→3D)
  generate-descriptions  Generate pose descriptions via Mistral API (text→3D)
  prepare-text3d         Convert descriptions + 3D keypoints to JSONL (text→3D)
  train-api              Fine-tune via Mistral API
  train-hf               Fine-tune locally with Unsloth + LoRA
  train-hub              Fine-tune with Unsloth + push to HF Hub
  evaluate               Run evaluation and compute metrics

Run 'uv run main.py <command> --help' for command-specific options.
"""


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        sys.exit(0)

    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"Unknown command: {command}")
        print(USAGE)
        sys.exit(1)

    module = COMMANDS[command]
    extra_args = sys.argv[2:]
    cmd = [sys.executable, module + ".py"] + extra_args
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
