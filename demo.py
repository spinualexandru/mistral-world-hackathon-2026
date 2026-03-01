"""Gradio demo: interactive 3D pose viewer with optional model inference."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import plotly.graph_objects as go

from config import (
    BODY_PART_GROUPS,
    COORD_MAX,
    COORD_MIN,
    HF_MODEL_NAME,
    HF_OUTPUT_DIR,
    SKELETON_EDGES,
    SYSTEM_PROMPT,
    TEST_JSONL,
    TEXT3D_SYSTEM_PROMPT,
    TEXT3D_USER_PROMPT_PREFIX,
)
from utils import (
    dequantize_array,
    format_2d_input,
    mpjpe,
    normalize_2d,
    parse_3d_output,
    per_body_part_mpjpe,
)

# ---------------------------------------------------------------------------
# Color palette per body part
# ---------------------------------------------------------------------------
PART_COLORS = {
    "body": "royalblue",
    "feet": "orange",
    "face": "lightgray",
    "left_hand": "seagreen",
    "right_hand": "mediumseagreen",
}

# Build joint→color lookup (133 entries)
JOINT_COLORS: list[str] = []
for _part, _indices in BODY_PART_GROUPS.items():
    for _ in _indices:
        JOINT_COLORS.append(PART_COLORS[_part])
# Ensure correct ordering (BODY_PART_GROUPS is contiguous 0-132)
assert len(JOINT_COLORS) == 133

# ---------------------------------------------------------------------------
# Test data loading
# ---------------------------------------------------------------------------

_test_samples: list[dict] = []


def load_test_samples() -> list[dict]:
    global _test_samples
    if _test_samples:
        return _test_samples
    if not TEST_JSONL.exists():
        return []
    with open(TEST_JSONL) as f:
        for line in f:
            rec = json.loads(line)
            msgs = rec["messages"]
            gt_bins = parse_3d_output(msgs[2]["content"])
            if gt_bins is None:
                continue
            _test_samples.append({
                "user_content": msgs[1]["content"],
                "gt_bins": gt_bins,
                "gt_3d": dequantize_array(gt_bins, vmin=COORD_MIN, vmax=COORD_MAX),
            })
    return _test_samples


# ---------------------------------------------------------------------------
# Model loading — two slots: base model + LoRA fine-tuned
# ---------------------------------------------------------------------------

_lora_model = None
_lora_tokenizer = None
_base_model = None
_base_tokenizer = None
_text3d_model = None
_text3d_tokenizer = None


def _load_unsloth(name_or_path: str):
    """Load a model via unsloth. Returns (model, tokenizer)."""
    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        name_or_path, load_in_4bit=True
    )
    FastVisionModel.for_inference(model)
    return model, tokenizer


def load_lora_model(model_path: str) -> str:
    global _lora_model, _lora_tokenizer
    model_path = model_path.strip()
    if not model_path:
        return "No path provided."
    p = Path(model_path)
    if not p.exists():
        return f"Path not found: {p}"
    try:
        _lora_model, _lora_tokenizer = _load_unsloth(str(p))
        return f"LoRA model loaded from {p}"
    except Exception as e:
        _lora_model, _lora_tokenizer = None, None
        return f"Failed: {e}"


def load_base_model(model_name: str) -> str:
    global _base_model, _base_tokenizer
    model_name = model_name.strip()
    if not model_name:
        return "No model name provided."
    try:
        _base_model, _base_tokenizer = _load_unsloth(model_name)
        return f"Base model loaded: {model_name}"
    except Exception as e:
        _base_model, _base_tokenizer = None, None
        return f"Failed: {e}"


def _get_text_tokenizer(processor):
    """Extract the raw text tokenizer from a processor or tokenizer."""
    # FastVisionModel returns a processor for vision models — we need the
    # inner tokenizer for text-only inference to avoid image parsing.
    if hasattr(processor, "tokenizer"):
        return processor.tokenizer
    return processor


def _run_inference_on(model, tokenizer, user_content: str) -> str | None:
    """Run inference with a specific model/tokenizer pair."""
    if model is None or tokenizer is None:
        return None
    text_tok = _get_text_tokenizer(tokenizer)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    input_text = text_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = text_tok(input_text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=1200, do_sample=False)
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    return text_tok.decode(generated, skip_special_tokens=True)


def run_lora_inference(user_content: str) -> str | None:
    return _run_inference_on(_lora_model, _lora_tokenizer, user_content)


def run_base_inference(user_content: str) -> str | None:
    return _run_inference_on(_base_model, _base_tokenizer, user_content)


def load_text3d_model(model_path: str) -> str:
    global _text3d_model, _text3d_tokenizer
    model_path = model_path.strip()
    if not model_path:
        return "No path provided."
    p = Path(model_path)
    if not p.exists():
        return f"Path not found: {p}"
    try:
        _text3d_model, _text3d_tokenizer = _load_unsloth(str(p))
        return f"Text3D model loaded from {p}"
    except Exception as e:
        _text3d_model, _text3d_tokenizer = None, None
        return f"Failed: {e}"


def _run_text3d_inference(user_content: str) -> str | None:
    """Run inference using the text3d model with TEXT3D_SYSTEM_PROMPT.

    Uses token-by-token generation with early stopping: if the last N
    decoded tokens contain no valid joint lines, stop generating.
    """
    import time as _time

    if _text3d_model is None or _text3d_tokenizer is None:
        return None
    text_tok = _get_text_tokenizer(_text3d_tokenizer)
    messages = [
        {"role": "system", "content": TEXT3D_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    input_text = text_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = text_tok(input_text, return_tensors="pt").to(_text3d_model.device)

    # Custom stopping criteria: stop if we see 3+ consecutive non-joint lines
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    import re as _re2
    _jp = _re2.compile(r"^\s*\w[\w\d_]*\s*:\s*-?\d+\s+-?\d+\s+-?\d+\s*$")

    class StopOnGarbage(StoppingCriteria):
        def __init__(self, tokenizer, max_bad_lines=3):
            self.tokenizer = tokenizer
            self.max_bad_lines = max_bad_lines

        def __call__(self, input_ids, scores, **kwargs):
            text = self.tokenizer.decode(input_ids[0][-60:], skip_special_tokens=True)
            recent_lines = [l for l in text.splitlines() if l.strip()]
            if len(recent_lines) < self.max_bad_lines:
                return False
            # If last N non-empty lines are all non-joint, stop
            tail = recent_lines[-self.max_bad_lines:]
            return all(not _jp.match(l) for l in tail)

    stop = StoppingCriteriaList([StopOnGarbage(text_tok)])

    t0 = _time.time()
    outputs = _text3d_model.generate(
        **inputs, max_new_tokens=1200, do_sample=False,
        stopping_criteria=stop,
    )
    elapsed = _time.time() - t0
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    n_tokens = len(generated)
    print(f"  Text3D inference: {n_tokens} tokens in {elapsed:.1f}s ({n_tokens/max(elapsed,0.1):.1f} tok/s)")

    full_text = text_tok.decode(generated, skip_special_tokens=True)

    # Trim after last valid joint line to discard garbage
    import re as _re
    _joint_pat = _re.compile(r"^(\w[\w\d_]*)\s*:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$")
    lines = full_text.splitlines()
    last_valid = -1
    for i, line in enumerate(lines):
        if _joint_pat.match(line.strip()):
            last_valid = i
    if last_valid >= 0:
        return "\n".join(lines[:last_valid + 1])
    return full_text


# ---------------------------------------------------------------------------
# 2D wholebody pose detection (lazy)
# ---------------------------------------------------------------------------

_wholebody = None

# BGR colors matching PART_COLORS for cv2 drawing
_PART_BGR = {
    "body": (255, 120, 65),       # royalblue-ish
    "feet": (0, 165, 255),        # orange
    "face": (200, 200, 200),      # lightgray
    "left_hand": (87, 139, 46),   # seagreen
    "right_hand": (113, 179, 60), # mediumseagreen
}

# Per-joint BGR color list
_JOINT_BGR: list[tuple[int, int, int]] = []
for _p, _idxs in BODY_PART_GROUPS.items():
    for _ in _idxs:
        _JOINT_BGR.append(_PART_BGR[_p])


def get_wholebody():
    global _wholebody
    if _wholebody is None:
        from rtmlib import Wholebody
        _wholebody = Wholebody(
            to_openpose=False,
            mode="balanced",
            backend="onnxruntime",
            device="cpu",
        )
    return _wholebody


def draw_keypoints_on_image(
    image_rgb: np.ndarray,
    keypoints: np.ndarray,
    scores: np.ndarray,
    score_thr: float = 0.3,
) -> np.ndarray:
    """Draw colored keypoint circles on a copy of the image (RGB in, RGB out)."""
    vis = image_rgb.copy()
    for j in range(len(keypoints)):
        if scores[j] < score_thr:
            continue
        x, y = int(keypoints[j, 0]), int(keypoints[j, 1])
        bgr = _JOINT_BGR[j]
        rgb = (bgr[2], bgr[1], bgr[0])
        cv2.circle(vis, (x, y), 3, rgb, -1)
    return vis


# ---------------------------------------------------------------------------
# 3D mesh geometry helpers
# ---------------------------------------------------------------------------

_SPHERE_N_LAT = 6
_SPHERE_N_LON = 8


def _sphere_mesh(center: np.ndarray, radius: float):
    """UV sphere mesh. Returns (verts, tris) arrays."""
    n_lat, n_lon = _SPHERE_N_LAT, _SPHERE_N_LON
    verts = [center + np.array([0, 0, radius])]  # top pole
    for i in range(1, n_lat):
        lat = np.pi * i / n_lat
        for j in range(n_lon):
            lon = 2 * np.pi * j / n_lon
            verts.append(center + radius * np.array([
                np.sin(lat) * np.cos(lon),
                np.sin(lat) * np.sin(lon),
                np.cos(lat),
            ]))
    verts.append(center + np.array([0, 0, -radius]))  # bottom pole
    verts = np.array(verts)

    tris = []
    # Top cap
    for j in range(n_lon):
        tris.append([0, 1 + j, 1 + (j + 1) % n_lon])
    # Body quads
    for i in range(n_lat - 2):
        for j in range(n_lon):
            a = 1 + i * n_lon + j
            b = 1 + i * n_lon + (j + 1) % n_lon
            c = 1 + (i + 1) * n_lon + j
            d = 1 + (i + 1) * n_lon + (j + 1) % n_lon
            tris.append([a, c, b])
            tris.append([b, c, d])
    # Bottom cap
    bottom = len(verts) - 1
    base = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        tris.append([bottom, base + (j + 1) % n_lon, base + j])
    return verts, np.array(tris)


_CYL_N_SIDES = 6


def _cylinder_mesh(p1: np.ndarray, p2: np.ndarray, radius: float):
    """Cylinder mesh between two points. Returns (verts, tris)."""
    d = p2 - p1
    length = np.linalg.norm(d)
    if length < 1e-8:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    d_n = d / length

    # Perpendicular basis
    ref = np.array([1, 0, 0]) if abs(d_n[0]) < 0.9 else np.array([0, 1, 0])
    perp = np.cross(d_n, ref)
    perp /= np.linalg.norm(perp)
    perp2 = np.cross(d_n, perp)

    n = _CYL_N_SIDES
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circle = np.array([np.cos(a) * perp + np.sin(a) * perp2 for a in angles]) * radius

    bottom = p1 + circle
    top = p2 + circle
    verts = np.vstack([bottom, top])

    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris.append([i, j, n + j])
        tris.append([i, n + j, n + i])
    return verts, np.array(tris)


# ---------------------------------------------------------------------------
# 3D visualization — stick-figure mesh
# ---------------------------------------------------------------------------

# Joint sphere sizes by body part (relative to coord space ~[-1.5, 1.5])
_JOINT_RADIUS = {
    "body": 0.025,
    "feet": 0.02,
    "face": None,  # scatter only
    "left_hand": 0.015,
    "right_hand": 0.015,
}
_BONE_RADIUS = 0.012


def _h3wb_to_plotly(coords: np.ndarray) -> np.ndarray:
    """Remap H3WB axes (X=right, Y=down, Z=forward) to Plotly (X=right, Y=forward, Z=up)."""
    out = np.empty_like(coords)
    out[..., 0] = coords[..., 0]   # X → X (left-right)
    out[..., 1] = coords[..., 2]   # Z → Y (depth/forward)
    out[..., 2] = -coords[..., 1]  # -Y → Z (up, flip since Y points down)
    return out


def _error_to_rgb(error: float, max_error: float) -> str:
    """Map error value to green→yellow→red color string."""
    t = min(error / max(max_error, 1e-8), 1.0)
    if t < 0.5:
        # green → yellow
        r = int(255 * (t * 2))
        g = 255
    else:
        # yellow → red
        r = 255
        g = int(255 * (1 - (t - 0.5) * 2))
    return f"rgb({r},{g},0)"


def _build_mesh_traces(
    coords: np.ndarray,
    joint_errors: np.ndarray | None = None,
    opacity: float = 1.0,
    ghost: bool = False,
) -> list:
    """Build Mesh3d + Scatter3d traces for a stick-figure skeleton.

    Args:
        coords: (133, 3) joint coordinates.
        joint_errors: optional (133,) per-joint error for heatmap coloring.
        opacity: mesh opacity (use < 1.0 for ghost/GT overlay).
        ghost: if True, render in uniform translucent gray.
    """
    coords = _h3wb_to_plotly(coords)
    all_verts = []
    all_tris = []
    all_facecolors = []
    vert_offset = 0

    # Precompute error colormap
    if joint_errors is not None:
        max_err = float(np.percentile(joint_errors, 95))  # clip outliers
        error_colors = [_error_to_rgb(joint_errors[j], max_err) for j in range(len(coords))]
    else:
        error_colors = None

    ghost_color = "rgba(180,180,180,0.3)"

    # Joint spheres (skip face)
    for part_name, indices in BODY_PART_GROUPS.items():
        r = _JOINT_RADIUS[part_name]
        if r is None:
            continue
        for idx in indices:
            if ghost:
                color = ghost_color
            elif error_colors is not None:
                color = error_colors[idx]
            else:
                color = PART_COLORS[part_name]
            v, t = _sphere_mesh(coords[idx], r)
            all_verts.append(v)
            all_tris.append(t + vert_offset)
            all_facecolors.extend([color] * len(t))
            vert_offset += len(v)

    # Bone cylinders
    for i, j in SKELETON_EDGES:
        if i >= len(coords) or j >= len(coords):
            continue
        v, t = _cylinder_mesh(coords[i], coords[j], _BONE_RADIUS)
        if len(v) == 0:
            continue
        if ghost:
            color = ghost_color
        elif error_colors is not None:
            color = error_colors[i]
        else:
            color = JOINT_COLORS[i]
        all_verts.append(v)
        all_tris.append(t + vert_offset)
        all_facecolors.extend([color] * len(t))
        vert_offset += len(v)

    traces = []
    if all_verts:
        av = np.vstack(all_verts)
        at = np.vstack(all_tris)
        traces.append(go.Mesh3d(
            x=av[:, 0], y=av[:, 1], z=av[:, 2],
            i=at[:, 0], j=at[:, 1], k=at[:, 2],
            facecolor=all_facecolors,
            flatshading=True,
            hoverinfo="skip",
            opacity=opacity,
        ))

    # Face as small scatter (too dense for spheres)
    face_idx = BODY_PART_GROUPS["face"]
    if ghost:
        face_color = "lightgray"
        face_opacity = 0.2
    elif joint_errors is not None:
        face_max = float(np.percentile(joint_errors, 95))
        face_color = [_error_to_rgb(joint_errors[j], face_max) for j in face_idx]
        face_opacity = 0.8
    else:
        face_color = "lightgray"
        face_opacity = 0.6
    traces.append(go.Scatter3d(
        x=coords[face_idx, 0],
        y=coords[face_idx, 1],
        z=coords[face_idx, 2],
        mode="markers",
        marker=dict(size=2, color=face_color, opacity=face_opacity),
        name="face",
        hoverinfo="skip",
    ))
    return traces


def _scene_layout():
    return dict(
        xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
        aspectmode="data",
    )


def make_3d_figure(coords: np.ndarray, title: str = "") -> go.Figure:
    """Stick-figure 3D mesh from (133, 3) coords."""
    fig = go.Figure(data=_build_mesh_traces(coords))
    fig.update_layout(
        title=title,
        scene=_scene_layout(),
        margin=dict(l=0, r=0, t=30, b=0),
        height=550,
        showlegend=False,
    )
    return fig


def comparison_figure(
    left: np.ndarray | None,
    right: np.ndarray | None,
    left_title: str = "Left",
    right_title: str = "Right",
) -> go.Figure:
    """Side-by-side stick-figure skeletons. Either side can be None."""
    from plotly.subplots import make_subplots

    if left is not None and right is None:
        return make_3d_figure(left, title=left_title)
    if left is None and right is not None:
        return make_3d_figure(right, title=right_title)
    if left is None and right is None:
        return go.Figure()

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=[left_title, right_title],
    )
    for trace in _build_mesh_traces(left):
        fig.add_trace(trace, row=1, col=1)
    for trace in _build_mesh_traces(right):
        fig.add_trace(trace, row=1, col=2)

    axis_cfg = _scene_layout()
    fig.update_layout(
        scene=axis_cfg, scene2=axis_cfg,
        margin=dict(l=0, r=0, t=30, b=0),
        height=550, showlegend=False,
    )
    return fig


def overlay_figure(
    pred: np.ndarray,
    gt: np.ndarray,
    title: str = "Prediction vs Ground Truth",
) -> go.Figure:
    """Overlay prediction (error-colored) and GT (ghost) in the same 3D scene."""
    joint_errors = np.linalg.norm(pred - gt, axis=1)
    traces = []
    traces.extend(_build_mesh_traces(gt, ghost=True, opacity=0.4))
    traces.extend(_build_mesh_traces(pred, joint_errors=joint_errors))
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        scene=_scene_layout(),
        margin=dict(l=0, r=0, t=30, b=0),
        height=550,
        showlegend=False,
    )
    return fig


def radar_figure(pred_3d: np.ndarray, gt_3d: np.ndarray) -> go.Figure:
    """Per-body-part MPJPE radar chart."""
    per_part = per_body_part_mpjpe(pred_3d, gt_3d)
    parts = list(per_part.keys())
    values = [per_part[p] for p in parts]
    # Close the polygon
    parts_closed = parts + [parts[0]]
    values_closed = values + [values[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values_closed,
        theta=parts_closed,
        fill="toself",
        fillcolor="rgba(99,110,250,0.2)",
        line=dict(color="rgb(99,110,250)", width=2),
        marker=dict(size=6),
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, showticklabels=True),
        ),
        title="Per-Body-Part MPJPE",
        height=400,
        margin=dict(l=60, r=60, t=40, b=40),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Metrics formatting
# ---------------------------------------------------------------------------


def format_metrics(pred_3d: np.ndarray, gt_3d: np.ndarray) -> str:
    overall = mpjpe(pred_3d, gt_3d)
    per_part = per_body_part_mpjpe(pred_3d, gt_3d)
    lines = [f"**MPJPE (overall): {overall:.4f}**", ""]
    for part, val in per_part.items():
        lines.append(f"- {part}: {val:.4f}")
    return "\n".join(lines)


def _infer_and_parse(run_fn, user_content: str) -> tuple[np.ndarray | None, str]:
    """Run inference → parse → dequantize.  Returns (coords_3d | None, status)."""
    try:
        raw = run_fn(user_content)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, f"crashed, invalid output ({type(e).__name__}: {e})"
    if raw is None:
        return None, "model not loaded"

    # Count how many joints the regex matches before the threshold check
    import re
    from config import ALL_JOINTS
    _pat = re.compile(r"^(\w[\w\d_]*)\s*:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$")
    joint_set = set(ALL_JOINTS)
    matched = [m.group(1) for line in raw.strip().splitlines()
               if (m := _pat.match(line.strip())) and m.group(1) in joint_set]

    bins = parse_3d_output(raw, min_ratio=0.1)  # lenient for demo visualization
    n_unique = len(set(matched))
    if bins is None:
        n_lines = len(raw.strip().splitlines())
        snippet = raw[:300].replace("\n", " ")
        return None, (
            f"invalid output — {n_unique} unique joints parsed "
            f"from {n_lines} lines ({len(raw)} chars)\n\n"
            f"First 300 chars: `{snippet}`"
        )
    return dequantize_array(bins, vmin=COORD_MIN, vmax=COORD_MAX), f"ok ({n_unique}/133 joints)"


# ---------------------------------------------------------------------------
# Gradio callbacks
# ---------------------------------------------------------------------------


def on_browse_sample(idx: int):
    """Show GT, overlay with error heatmap, radar chart, and metrics."""
    samples = load_test_samples()
    if not samples:
        return go.Figure(), go.Figure(), go.Figure(), "No test data found. Run `prepare_data.py` first."
    idx = int(idx) % len(samples)
    s = samples[idx]
    gt_3d = s["gt_3d"]
    lines = [f"**Sample {idx + 1} / {len(samples)}**"]

    # Run both models
    base_3d, base_status = _infer_and_parse(run_base_inference, s["user_content"])
    lora_3d, lora_status = _infer_and_parse(run_lora_inference, s["user_content"])

    # GT figure (always shown)
    gt_fig = make_3d_figure(gt_3d, title="Ground Truth")

    # Overlay figure — show best available prediction over GT
    pred_3d = lora_3d if lora_3d is not None else base_3d
    if pred_3d is not None:
        ovl_fig = overlay_figure(pred_3d, gt_3d, title="Prediction vs GT (error heatmap)")
    else:
        ovl_fig = go.Figure()

    # Radar chart
    if lora_3d is not None:
        rdr_fig = radar_figure(lora_3d, gt_3d)
    elif base_3d is not None:
        rdr_fig = radar_figure(base_3d, gt_3d)
    else:
        rdr_fig = go.Figure()

    # Metrics
    if base_3d is not None:
        lines.append(f"\n**Base model:** MPJPE = {mpjpe(base_3d, gt_3d):.4f}")
    else:
        lines.append(f"\n**Base model:** {base_status}")

    if lora_3d is not None:
        lines.append(f"\n**LoRA fine-tuned:** MPJPE = {mpjpe(lora_3d, gt_3d):.4f}")
        lines.append("\n" + format_metrics(lora_3d, gt_3d))
    else:
        lines.append(f"\n**LoRA fine-tuned:** {lora_status}")

    return gt_fig, ovl_fig, rdr_fig, "\n".join(lines)


def on_custom_input(text: str):
    """Run both models on pasted 2D keypoints text."""
    if _lora_model is None and _base_model is None:
        return go.Figure(), "Load at least one model first."
    if not text.strip():
        return go.Figure(), "Paste 2D keypoints text."

    base_3d, base_status = _infer_and_parse(run_base_inference, text)
    lora_3d, lora_status = _infer_and_parse(run_lora_inference, text)

    fig = comparison_figure(
        base_3d, lora_3d,
        left_title="Base Model", right_title="LoRA Fine-tuned",
    )

    lines = []
    if base_3d is not None:
        lines.append("**Base model:** predicted 3D pose")
    else:
        lines.append(f"**Base model:** {base_status}")
    if lora_3d is not None:
        lines.append("**LoRA fine-tuned:** predicted 3D pose")
    else:
        lines.append(f"**LoRA fine-tuned:** {lora_status}")

    return fig, "\n\n".join(lines)


def on_image_input(image: np.ndarray | None):
    """Detect 2D keypoints from image, run both models for comparison."""
    if image is None:
        return None, go.Figure(), "Upload an image."

    # Detect 2D wholebody keypoints
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    try:
        detector = get_wholebody()
        keypoints, scores = detector(bgr)
    except Exception as e:
        return image, go.Figure(), f"Detection failed: {e}"

    if len(keypoints) == 0:
        return image, go.Figure(), "No person detected in image."

    # Pick most-confident person
    best = int(np.argmax([s.mean() for s in scores]))
    kp2d = keypoints[best]   # (133, 2) pixel coords
    sc = scores[best]         # (133,)

    annotated = draw_keypoints_on_image(image, kp2d, sc)

    if _lora_model is None and _base_model is None:
        return annotated, go.Figure(), (
            f"Detected {int((sc > 0.3).sum())}/133 keypoints (score > 0.3).\n\n"
            "Load a model to get 3D prediction."
        )

    # Normalize → format → infer both
    kp2d_norm = normalize_2d(kp2d)
    user_content = format_2d_input(kp2d_norm)

    base_3d, base_status = _infer_and_parse(run_base_inference, user_content)
    lora_3d, lora_status = _infer_and_parse(run_lora_inference, user_content)

    fig = comparison_figure(
        base_3d, lora_3d,
        left_title="Base Model", right_title="LoRA Fine-tuned",
    )

    n_det = int((sc > 0.3).sum())
    lines = [f"Detected {n_det}/133 keypoints (score > 0.3)"]
    if base_3d is not None:
        lines.append("**Base model:** produced 3D pose")
    else:
        lines.append(f"**Base model:** {base_status}")
    if lora_3d is not None:
        lines.append("**LoRA fine-tuned:** produced 3D pose")
    else:
        lines.append(f"**LoRA fine-tuned:** {lora_status}")

    return annotated, fig, "\n\n".join(lines)


def on_text3d_input(description: str):
    """Generate 3D pose from natural language description."""
    if _text3d_model is None:
        return go.Figure(), "Load the Text-to-3D model first."
    if not description.strip():
        return go.Figure(), "Enter a pose description."

    user_content = TEXT3D_USER_PROMPT_PREFIX + description
    pred_3d, status = _infer_and_parse(
        lambda uc: _run_text3d_inference(uc), user_content
    )

    if pred_3d is not None:
        fig = make_3d_figure(pred_3d, title="Generated 3D Pose")
        return fig, f"Generated pose for: *\"{description}\"*\n\n{status}"
    else:
        return go.Figure(), f"Failed to generate pose: {status}"


# ---------------------------------------------------------------------------
# Build Gradio UI
# ---------------------------------------------------------------------------


def build_app() -> gr.Blocks:
    samples = load_test_samples()
    max_idx = max(len(samples) - 1, 0)

    with gr.Blocks(title="3D Pose Viewer") as app:
        gr.Markdown("# 3D Whole-Body Pose Viewer")
        gr.Markdown(
            "Load the **base model** and the **LoRA fine-tuned** model to compare "
            "how fine-tuning improves 3D pose prediction."
        )

        # --- Model loading: two rows ---
        with gr.Row():
            base_name = gr.Textbox(
                label="Base model (HuggingFace name)",
                value=HF_MODEL_NAME,
                scale=3,
            )
            base_btn = gr.Button("Load Base", scale=1)
            base_status = gr.Textbox(label="Base status", interactive=False, scale=2)
        base_btn.click(fn=load_base_model, inputs=base_name, outputs=base_status)

        with gr.Row():
            lora_path = gr.Textbox(
                label="LoRA adapter path",
                value=str(HF_OUTPUT_DIR),
                scale=3,
            )
            lora_btn = gr.Button("Load LoRA", scale=1)
            lora_status = gr.Textbox(label="LoRA status", interactive=False, scale=2)
        lora_btn.click(fn=load_lora_model, inputs=lora_path, outputs=lora_status)

        with gr.Row():
            text3d_path = gr.Textbox(
                label="Text-to-3D LoRA adapter path",
                value="output/hf_model_text3d",
                scale=3,
            )
            text3d_btn = gr.Button("Load Text3D", scale=1)
            text3d_status = gr.Textbox(label="Text3D status", interactive=False, scale=2)
        text3d_btn.click(fn=load_text3d_model, inputs=text3d_path, outputs=text3d_status)

        with gr.Tabs():
            # --- Tab 1: Test samples ---
            with gr.Tab("Test Samples"):
                sample_slider = gr.Slider(
                    minimum=0,
                    maximum=max_idx,
                    step=1,
                    value=0,
                    label=f"Sample index (0-{max_idx})",
                )
                browse_btn = gr.Button("Show")
                with gr.Row():
                    plot_gt = gr.Plot(label="Ground Truth")
                    plot_overlay = gr.Plot(label="Prediction vs GT (error heatmap)")
                with gr.Row():
                    plot_radar = gr.Plot(label="Per-Body-Part Error")
                    metrics_browse = gr.Markdown()

                browse_btn.click(
                    fn=on_browse_sample,
                    inputs=sample_slider,
                    outputs=[plot_gt, plot_overlay, plot_radar, metrics_browse],
                )

            # --- Tab 2: Custom input ---
            with gr.Tab("Custom Input"):
                custom_text = gr.Textbox(
                    label="Paste 2D keypoints (same format as training prompts)",
                    lines=10,
                    placeholder="nose: 128 134\nleft_eye: 130 130\n...",
                )
                predict_btn = gr.Button("Predict 3D")
                plot_custom = gr.Plot(label="Base vs LoRA")
                metrics_custom = gr.Markdown()

                predict_btn.click(
                    fn=on_custom_input,
                    inputs=custom_text,
                    outputs=[plot_custom, metrics_custom],
                )

            # --- Tab 3: Image → 3D Pose ---
            with gr.Tab("Image → 3D Pose"):
                img_input = gr.Image(label="Upload a photo of a person", type="numpy")
                img_btn = gr.Button("Detect & Predict")
                with gr.Row():
                    img_annotated = gr.Image(label="Detected 2D Keypoints")
                    plot_img = gr.Plot(label="Base vs LoRA")
                img_status = gr.Markdown()

                img_btn.click(
                    fn=on_image_input,
                    inputs=img_input,
                    outputs=[img_annotated, plot_img, img_status],
                )

            # --- Tab 4: Text → 3D Pose ---
            with gr.Tab("Text → 3D Pose"):
                gr.Markdown(
                    "Describe a human pose in natural language and the model "
                    "generates 3D whole-body coordinates. **Requires the Text3D "
                    "LoRA adapter** (loaded above)."
                )
                text3d_input = gr.Textbox(
                    label="Pose description",
                    lines=2,
                    placeholder="Person standing with arms raised above their head...",
                )
                gr.Examples(
                    examples=[
                        ["Person standing upright with arms at their sides"],
                        ["Someone sitting on a chair with hands on their knees"],
                        ["A person mid-stride while walking, left leg forward"],
                        ["Person waving with their right hand raised above their head"],
                        ["Someone reaching forward with both arms extended"],
                        ["Person in a squat position with arms out for balance"],
                        ["A figure leaning forward, looking down at the ground"],
                    ],
                    inputs=text3d_input,
                )
                text3d_predict_btn = gr.Button("Generate 3D Pose")
                plot_text3d = gr.Plot(label="Generated 3D Pose")
                text3d_info = gr.Markdown()

                text3d_predict_btn.click(
                    fn=on_text3d_input,
                    inputs=text3d_input,
                    outputs=[plot_text3d, text3d_info],
                )

    return app


if __name__ == "__main__":
    app = build_app()
    app.launch()
