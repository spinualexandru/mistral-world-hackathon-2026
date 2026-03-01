# 3D Whole-Body Pose Lifting via LLM Fine-Tuning

**Mistral Hackathon 2026 — Fine-Tuning Track**

Fine-tune Ministral 3B to predict 3D whole-body joint coordinates from 2D keypoint inputs. The model learns geometric reasoning over 133 COCO-WholeBody keypoints using the H3WB dataset (100K frames).

## Why this works

Base LLMs have zero geometric understanding of human body kinematics — they cannot predict 3D joint positions from 2D projections. Fine-tuning on H3WB teaches the model the 2D→3D lifting mapping, turning it into a lightweight pose estimator without custom architectures.

**Approach**: 2D coordinates are quantized to 256 discrete bins and presented as named joint tokens. The model predicts 3D bin indices per joint. Evaluation uses MPJPE (Mean Per-Joint Position Error) in root-relative normalized coordinate space — values track relative improvement across runs, not comparable to published mm-scale benchmarks.

## Quick start

```bash
# Install dependencies
uv sync --all-extras

# 1. Download H3WB dataset
uv run main.py download

# 2. Prepare JSONL training data
#    Default now subsamples for hackathon speed (see PREPARE_MAX_SAMPLES_2D in config.py)
uv run main.py prepare
uv run main.py prepare --max-samples 1000  # small subset
uv run main.py prepare --max-samples 0     # full dataset

# 3. Fine-tune locally with LoRA
#    Default base model is now 8B with laptop-friendly batch/accum defaults.
uv run main.py train-hf

# Optional: override model explicitly
uv run main.py train-hf --model mistralai/Ministral-8B-Instruct-2410

# 4. Evaluate
uv run main.py evaluate --model output/hf_model --compare-base
```

## Project structure

```
main.py              # CLI entrypoint
config.py            # Hyperparameters, paths, joint definitions
utils.py             # Normalization, quantization, parsing, metrics
download_data.py     # Download H3WB dataset
prepare_data.py      # NPZ/JSON → JSONL conversion
train_hf.py          # Fine-tune via HuggingFace LoRA
evaluate.py          # Inference + MPJPE metrics
train_hf_job.py      # Submit fine-tuning as HF Job (remote GPU)
demo.py              # Gradio demo: test samples, custom input, image→3D pose
```

## Results

| Version | Samples | Epochs | Best Eval Loss | Parse Rate | Joint Match | Body MPJPE | Hardware | Time |
|---------|---------|--------|---------------|------------|-------------|------------|----------|------|
| v1 | 2,500 | 3 | 0.2142 | ~75% | ~102/133 | — | A10G | ~99 min |
| v2 | 2,500 | 15 | 0.2066 (ep 7) | ~100% | 133/133 | 0.31 | A100 | ~165 min |
| v3 | 2,000 | 8 | 0.1368 (ep 6) | ~100% | 133/133 | 0.30 | A100 | ~150 min |
| v4 (text→3D) | 3,400 | 8 | 0.2026 (ep 6) | ~53% | 71/133 | — | A100 | ~89 min |

### v1 — 3 epochs, 2500 samples (LoRA)

**Training setup**:
- Base model: `unsloth/Ministral-3-3B-Instruct-2512` (Mistral3ForConditionalGeneration)
- LoRA: rank 16, alpha 32, dropout 0 (unsloth fast patching)
- Target modules: all attention + MLP projections (language layers only)
- Batch size 4, gradient accumulation 4 (effective batch 16)
- Learning rate: 2e-4, cosine schedule, warmup 5%
- Optimizer: adamw_8bit
- Data: 2000 train / 250 val / 250 test samples from H3WB
- Hardware: HF Jobs A10G-large (~99 min, 375 steps)

**Training loss**:

| Epoch | Train Loss | Eval Loss |
|-------|-----------|-----------|
| 0.01  | 1.2951    | —         |
| 0.33  | 0.3256    | —         |
| 1.0   | 0.2481    | 0.2448    |
| 2.0   | 0.2252    | 0.2220    |
| 3.0   | 0.2132    | 0.2142    |

**Inference quality** (from demo spot-checks):

| Model | Parse Rate | Joint Match | Notes |
|-------|-----------|-------------|-------|
| Base Ministral 3B (no fine-tuning) | ~0% | 0/133 | Outputs garbage text, no pose structure |
| LoRA 3-epoch | ~75%+ | ~102/133 | Recognizable poses, distortion in extremities |

Loss is still decreasing at epoch 3 (train 0.21, eval 0.21) — not yet converged. Training with 15 epochs next (same data).

### v2 — 15 epochs, 2500 samples (LoRA)

**Training setup**: Same as v1 except 15 epochs (1875 steps, ~165 min on A100-large).

**Training loss**:

| Epoch | Train Loss | Eval Loss | Notes |
|-------|-----------|-----------|-------|
| 1     | 0.2736    | 0.2563    | |
| 3     | 0.2157    | 0.2184    | ≈ v1 final |
| 5     | —         | 0.2094    | |
| 7     | 0.1868    | **0.2066** | **best eval loss** |
| 8     | —         | 0.2098    | overfitting begins |
| 10    | 0.1534    | 0.2204    | |
| 12    | 0.1140    | 0.2562    | |
| 15    | 0.0782    | 0.3133    | train memorized, eval degraded |

Eval loss bottomed out at **epoch 7** (0.2066) then climbed steadily — classic overfitting on 2500 samples. The final pushed checkpoint is epoch 15 (no `load_best_model_at_end` for this run). Future runs use `load_best_model_at_end=True`.

**Inference quality** (epoch 15 checkpoint, from demo):

| Model | Parse Rate | Joint Match | Body MPJPE | Overall MPJPE |
|-------|-----------|-------------|------------|---------------|
| Base Ministral 3B | ~0% | 0/133 | — | — |
| LoRA 15-epoch | ~100% | 133/133 | 0.31 | 1.78 |

Per-body-part MPJPE: body 0.31, feet 1.22, face 2.08, left hand 1.63, right hand 2.32. Core body joints are well-predicted; extremities (hands, face) need more data.

### v3 — 8 epochs, 2000 samples (LoRA, 2D→3D)

**Training setup**: Same as v1/v2 except 8 epochs, 2000 train / 250 val samples, and `load_best_model_at_end=True` (auto-selects best checkpoint by eval loss). 1704 steps, ~150 min on A100-large.

**Training loss**:

| Epoch | Train Loss | Eval Loss | Notes |
|-------|-----------|-----------|-------|
| 1     | 0.2835    | 0.2633    | |
| 2     | 0.2227    | 0.2198    | |
| 3     | 0.1987    | 0.1970    | |
| 4     | 0.1665    | 0.1668    | |
| 5     | 0.1366    | 0.1430    | |
| 6     | 0.1138    | **0.1368** | **best eval loss** |
| 7     | 0.0926    | 0.1399    | overfitting begins |
| 8     | 0.0788    | 0.1462    | |

Best eval loss **0.1368** at epoch 6 — a 34% improvement over v2's best (0.2066). `load_best_model_at_end=True` ensures the pushed checkpoint is epoch 6, not epoch 8.

**Inference quality** (best checkpoint, from demo):

| Metric | v2 | v3 | Improvement |
|--------|-----|-----|-------------|
| Body MPJPE | 0.31 | 0.30 | 3% |
| Feet MPJPE | 1.22 | 0.16 | **87%** |
| Face MPJPE | 2.08 | 1.64 | 21% |
| Left Hand MPJPE | 1.63 | 1.63 | — |
| Right Hand MPJPE | 2.32 | 2.32 | — |
| Overall MPJPE | 1.78 | 1.51 | **15%** |

Massive improvement on feet (1.22→0.16), solid gains on face and overall. Hand accuracy unchanged — likely needs dedicated hand data or higher LoRA rank.

### v4 — 8 epochs, 3400 samples (LoRA, text→3D)

**First text-to-3D model**: Given a natural language description (e.g., "person standing with arms raised"), generate full 3D whole-body pose coordinates. This is only possible because the backbone is an LLM — specialized pose models can't accept text input.

**Training setup**: Same LoRA config as v3, but trained on text→3D data (action descriptions paired with 3D keypoints). Separate adapter from 2D→3D. 3400 train / 425 val samples, 1000 steps, ~89 min on A100-large. `load_best_model_at_end=True`.

**Training loss**:

| Epoch | Train Loss | Eval Loss | Notes |
|-------|-----------|-----------|-------|
| 1     | 0.3253    | 0.2628    | |
| 2     | 0.2539    | 0.2340    | |
| 3     | 0.2265    | 0.2206    | |
| 4     | 0.2097    | 0.2125    | |
| 5     | 0.1966    | 0.2060    | |
| 6     | 0.1851    | **0.2026** | **best eval loss** |
| 7     | 0.1764    | 0.2032    | |
| 8     | 0.1694    | 0.2048    | |

**Inference quality** (from demo spot-checks):

| Metric | Value | Notes |
|--------|-------|-------|
| Parse Rate | ~53% | 71/133 joints |
| Body joints | Recognizable | Core pose matches description |
| Hands/face | Missing | Not enough training variety |

The model generates recognizable body poses from text descriptions — "standing" produces an upright skeleton, "leaning forward" produces a tilted one. However, with only 3400 training samples (derived from ~15 H3.6M action categories), hand and face joints are often missing. Next steps: generate more descriptions (target 20K+) and train longer.

## Key design decisions

- **Quantized bins (256)** over decimal representation — consistent tokenization, one prediction per coordinate
- **Root-relative normalization** — hip midpoint as origin, scale by max absolute coordinate
- **COCO-WholeBody joint order** — 17 body + 6 feet + 68 face + 21 left hand + 21 right hand
- **HuggingFace LoRA training** — local or remote GPU via HF Jobs
