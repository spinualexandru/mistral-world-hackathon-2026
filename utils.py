"""Normalization, quantization, parsing, and metric helpers."""

from __future__ import annotations

import re

import numpy as np

from config import (
    ALL_JOINTS,
    BODY_PART_GROUPS,
    COORD_2D_MAX,
    COORD_2D_MIN,
    COORD_MAX,
    COORD_MIN,
    NUM_BINS,
    NUM_JOINTS,
    ROOT_JOINT_INDICES,
    SYSTEM_PROMPT,
    TEXT3D_SYSTEM_PROMPT,
    TEXT3D_USER_PROMPT_PREFIX,
    USER_PROMPT_PREFIX,
)

# -------------------------------------------------------------------------
# Normalization
# -------------------------------------------------------------------------


def normalize_3d(coords_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Root-relative + scale normalization for 3D coordinates.

    Root = midpoint of left_hip and right_hip (COCO-WholeBody convention).

    Args:
        coords_3d: (J, 3) raw 3D joint positions.

    Returns:
        normalized: (J, 3) normalized coordinates.
        root: (3,) root joint position (for de-normalization).
        scale: scalar scale factor used.
    """
    i, j = ROOT_JOINT_INDICES
    root = (coords_3d[i] + coords_3d[j]) / 2.0
    centered = coords_3d - root

    # Scale by the maximum absolute coordinate value (robust to outliers)
    scale = float(np.abs(centered).max())
    if scale < 1e-8:
        scale = 1.0
    normalized = centered / scale
    return normalized, root, scale


def normalize_2d(coords_2d: np.ndarray) -> np.ndarray:
    """Normalize 2D coords to [0, 1] relative to bounding box.

    Args:
        coords_2d: (J, 2) raw 2D keypoints.

    Returns:
        (J, 2) normalized to [0, 1].
    """
    bbox_min = coords_2d.min(axis=0)
    bbox_max = coords_2d.max(axis=0)
    span = bbox_max - bbox_min
    span[span < 1e-8] = 1.0
    return (coords_2d - bbox_min) / span


# -------------------------------------------------------------------------
# Quantization
# -------------------------------------------------------------------------


def quantize_array(
    arr: np.ndarray, vmin: float = COORD_MIN, vmax: float = COORD_MAX
) -> np.ndarray:
    """Quantize an entire array of floats to bin indices."""
    clamped = np.clip(arr, vmin, vmax)
    return np.round((clamped - vmin) / (vmax - vmin) * (NUM_BINS - 1)).astype(int)


def dequantize_array(
    bins: np.ndarray, vmin: float = COORD_MIN, vmax: float = COORD_MAX
) -> np.ndarray:
    """Dequantize an array of bin indices back to floats."""
    return vmin + bins.astype(float) / (NUM_BINS - 1) * (vmax - vmin)


# -------------------------------------------------------------------------
# Text formatting (for JSONL samples)
# -------------------------------------------------------------------------


def format_2d_input(coords_2d_norm: np.ndarray) -> str:
    """Format normalized 2D coordinates as text prompt.

    Quantizes 2D coords to bins and lists them with joint names.
    """
    bins = quantize_array(coords_2d_norm, vmin=COORD_2D_MIN, vmax=COORD_2D_MAX)
    lines = []
    for i, name in enumerate(ALL_JOINTS):
        bx, by = bins[i]
        lines.append(f"{name}: {bx} {by}")
    return USER_PROMPT_PREFIX + "\n".join(lines)


def format_3d_output(coords_3d_norm: np.ndarray) -> str:
    """Format normalized 3D coordinates as model response text.

    Quantizes 3D coords to bins and lists them with joint names.
    """
    bins = quantize_array(coords_3d_norm, vmin=COORD_MIN, vmax=COORD_MAX)
    lines = []
    for i, name in enumerate(ALL_JOINTS):
        bx, by, bz = bins[i]
        lines.append(f"{name}: {bx} {by} {bz}")
    return "\n".join(lines)


def build_conversation(coords_2d_norm: np.ndarray, coords_3d_norm: np.ndarray) -> dict:
    """Build a single JSONL conversation dict from normalized coords."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_2d_input(coords_2d_norm)},
            {"role": "assistant", "content": format_3d_output(coords_3d_norm)},
        ]
    }


def build_text3d_conversation(description: str, coords_3d_norm: np.ndarray) -> dict:
    """Build a text-to-3D conversation dict from description and normalized 3D coords."""
    return {
        "messages": [
            {"role": "system", "content": TEXT3D_SYSTEM_PROMPT},
            {"role": "user", "content": TEXT3D_USER_PROMPT_PREFIX + description},
            {"role": "assistant", "content": format_3d_output(coords_3d_norm)},
        ]
    }


# -------------------------------------------------------------------------
# Parsing model outputs
# -------------------------------------------------------------------------

_LINE_PATTERN = re.compile(r"^(\w[\w\d_]*)\s*:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$")


def parse_3d_output(text: str, min_ratio: float = 0.5) -> np.ndarray | None:
    """Parse model text output into (J, 3) quantized bin array.

    Returns None if parsing fails (wrong format / missing joints).
    min_ratio: minimum fraction of joints that must be found (default 0.5).
    """
    joint_to_idx = {name: i for i, name in enumerate(ALL_JOINTS)}
    result = np.zeros((NUM_JOINTS, 3), dtype=int)
    found = set()

    for line in text.strip().splitlines():
        m = _LINE_PATTERN.match(line.strip())
        if m is None:
            continue
        name = m.group(1)
        if name not in joint_to_idx:
            continue
        idx = joint_to_idx[name]
        result[idx] = [int(m.group(2)), int(m.group(3)), int(m.group(4))]
        found.add(name)

    if len(found) < NUM_JOINTS * min_ratio:
        return None  # too many missing joints
    return result


# -------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------


def mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean Per-Joint Position Error in mm (or normalized units).

    Args:
        pred: (J, 3) predicted 3D coords.
        gt: (J, 3) ground-truth 3D coords.

    Returns:
        Scalar MPJPE.
    """
    return float(np.mean(np.linalg.norm(pred - gt, axis=1)))


def pa_mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    """Procrustes-Aligned MPJPE (removes rotation, translation, scale)."""
    pred_aligned = procrustes_align(pred, gt)
    return mpjpe(pred_aligned, gt)


def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Align pred to gt via Procrustes analysis."""
    mu_pred = pred.mean(axis=0)
    mu_gt = gt.mean(axis=0)
    pred_c = pred - mu_pred
    gt_c = gt - mu_gt

    # Optimal rotation via SVD
    H = pred_c.T @ gt_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.eye(3)
    if d < 0:
        S[2, 2] = -1
    R = Vt.T @ S @ U.T

    # Optimal scale
    scale = np.trace(R @ H) / np.trace(pred_c.T @ pred_c)

    return scale * (pred_c @ R.T) + mu_gt


def per_body_part_mpjpe(
    pred: np.ndarray, gt: np.ndarray
) -> dict[str, float]:
    """Compute MPJPE per body-part group."""
    results = {}
    for part_name, indices in BODY_PART_GROUPS.items():
        results[part_name] = mpjpe(pred[indices], gt[indices])
    return results
