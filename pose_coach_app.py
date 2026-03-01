"""Gradio app: image -> 3D pose -> posture coaching feedback.

This is a separate application script for the "coaching assistant" use case
from IMPLEMENTATION.md. It uses the 2D->3D LoRA model and gives simple,
actionable posture feedback from predicted 3D joints.
"""

from __future__ import annotations

from pathlib import Path
import re

import cv2
import gradio as gr
import numpy as np
import plotly.graph_objects as go

from config import (
    ALL_JOINTS,
    BODY_PART_GROUPS,
    COORD_MAX,
    COORD_MIN,
    HF_OUTPUT_DIR,
    SYSTEM_PROMPT,
    SKELETON_EDGES,
)
from pose_features import extract_pose_features
from utils import dequantize_array, format_2d_input, normalize_2d

# ---------------------------------------------------------------------------
# Globals (lazy-loaded)
# ---------------------------------------------------------------------------

_model = None
_tokenizer = None
_detector = None


# ---------------------------------------------------------------------------
# Colors and plotting helpers
# ---------------------------------------------------------------------------

PART_RGB = {
    "body": (65, 120, 255),
    "feet": (255, 165, 0),
    "face": (200, 200, 200),
    "left_hand": (46, 139, 87),
    "right_hand": (60, 179, 113),
}

PART_PLOTLY = {
    "body": "royalblue",
    "feet": "orange",
    "face": "lightgray",
    "left_hand": "seagreen",
    "right_hand": "mediumseagreen",
}


def _h3wb_to_plotly(coords: np.ndarray) -> np.ndarray:
    """Map H3WB axes to a plotly-friendly convention."""
    out = np.empty_like(coords)
    out[:, 0] = coords[:, 0]     # X right -> X
    out[:, 1] = coords[:, 2]     # Z forward -> Y
    out[:, 2] = -coords[:, 1]    # Y down -> Z up
    return out


def make_pose_figure(coords_3d: np.ndarray) -> go.Figure:
    """Render a 3D skeleton with markers + line segments."""
    pts = _h3wb_to_plotly(coords_3d)
    fig = go.Figure()

    # Joints per body-part
    for part, idxs in BODY_PART_GROUPS.items():
        fig.add_trace(
            go.Scatter3d(
                x=pts[idxs, 0],
                y=pts[idxs, 1],
                z=pts[idxs, 2],
                mode="markers",
                marker=dict(size=3, color=PART_PLOTLY[part]),
                name=part,
                showlegend=True,
            )
        )

    # Skeleton edges
    x, y, z = [], [], []
    for i, j in SKELETON_EDGES:
        if i >= len(pts) or j >= len(pts):
            continue
        x.extend([pts[i, 0], pts[j, 0], None])
        y.extend([pts[i, 1], pts[j, 1], None])
        z.extend([pts[i, 2], pts[j, 2], None])
    fig.add_trace(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines",
            line=dict(color="gray", width=4),
            name="bones",
            showlegend=False,
        )
    )

    fig.update_layout(
        title="Predicted 3D Pose",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
        ),
        height=560,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


# ---------------------------------------------------------------------------
# Model and detector loading
# ---------------------------------------------------------------------------

def _load_model(model_path: str) -> None:
    global _model, _tokenizer
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(model_path, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    tokenizer = getattr(processor, "tokenizer", processor)

    _model = model
    _tokenizer = tokenizer


def load_model_ui(model_path: str) -> str:
    model_path = model_path.strip()
    if not model_path:
        return "No path provided."
    p = Path(model_path)
    if not p.exists():
        return f"Path not found: {p}"
    try:
        _load_model(str(p))
        return f"Loaded LoRA model from {p}"
    except Exception as exc:
        return f"Failed to load model: {exc}"


def get_detector():
    global _detector
    if _detector is None:
        from rtmlib import Wholebody

        _detector = Wholebody(
            to_openpose=False,
            mode="balanced",
            backend="onnxruntime",
            device="cpu",
        )
    return _detector


# ---------------------------------------------------------------------------
# Inference and feedback logic
# ---------------------------------------------------------------------------

_LINE_PATTERN = re.compile(r"^(\w[\w\d_]*)\s*:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$")


def _extract_bins(text: str) -> tuple[np.ndarray, set[str]]:
    joint_to_idx = {name: i for i, name in enumerate(ALL_JOINTS)}
    bins = np.zeros((len(ALL_JOINTS), 3), dtype=int)
    found = set()
    for raw_line in text.splitlines():
        line = raw_line.strip().rstrip(",.;")
        m = _LINE_PATTERN.match(line)
        if not m:
            continue
        name = m.group(1)
        if name not in joint_to_idx:
            continue
        idx = joint_to_idx[name]
        bins[idx] = [int(m.group(2)), int(m.group(3)), int(m.group(4))]
        found.add(name)
    bins = np.clip(bins, 0, 255)
    return bins, found


def _infer_3d_from_2d(kp2d: np.ndarray) -> tuple[np.ndarray | None, str]:
    if _model is None or _tokenizer is None:
        return None, "Model not loaded."

    user_content = format_2d_input(normalize_2d(kp2d))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    input_text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tokenizer(input_text, return_tensors="pt").to(_model.device)

    outputs = _model.generate(**inputs, max_new_tokens=2200, do_sample=False)
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    raw_text = _tokenizer.decode(generated, skip_special_tokens=True)

    parsed, found = _extract_bins(raw_text)
    parsed_count = len(found)
    if parsed_count < 30:
        return None, (
            f"Could not parse enough joints from model output "
            f"({parsed_count}/133 recognized)."
        )

    # For coaching, we must have a stable body core (17 body joints).
    core_required = set(
        [
            "nose",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ]
    )
    if not core_required.issubset(found):
        missing = sorted(core_required - found)
        return None, (
            f"Missing core joints for posture analysis: {', '.join(missing[:6])}"
            + ("..." if len(missing) > 6 else "")
        )

    coords_3d = dequantize_array(parsed, vmin=COORD_MIN, vmax=COORD_MAX)
    return coords_3d, f"Parsed joints: {parsed_count}/133"


def _build_coaching_feedback(coords_3d: np.ndarray, n_detected_2d: int) -> str:
    features = extract_pose_features(coords_3d)

    score = 100
    tips = []

    # Torso
    torso = features["torso_lean"]
    if torso == "leaning_forward":
        score -= 15
        tips.append("Bring your chest up slightly to reduce forward lean.")
    elif torso == "leaning_back":
        score -= 12
        tips.append("Reduce backward lean and stack shoulders over hips.")
    elif torso == "leaning_side":
        score -= 12
        tips.append("Center your torso to avoid side leaning.")

    # Head
    head = features["head_tilt"]
    if head == "looking_down":
        score -= 10
        tips.append("Keep your head neutral and look forward.")
    elif head in ("tilted_left", "tilted_right"):
        score -= 8
        tips.append("Level your head to reduce neck tilt.")

    # Knees
    if features["left_knee_state"] == "acute":
        score -= 12
        tips.append("Left knee is sharply bent; align it with your stance goal.")
    if features["right_knee_state"] == "acute":
        score -= 12
        tips.append("Right knee is sharply bent; align it with your stance goal.")

    # Symmetry
    if not features["arms_symmetric"]:
        score -= 8
        tips.append("Arms are asymmetric; even them out if this is intended as a neutral pose.")

    # Detection quality
    if n_detected_2d < 100:
        score -= 6
        tips.append("Image/keypoint quality is limited; use a clearer full-body image for better feedback.")

    score = max(0, min(100, score))
    rating_10 = max(1, min(10, int(round(score / 10.0))))
    if rating_10 >= 8:
        rating = "Good"
    elif rating_10 >= 6:
        rating = "Fair"
    else:
        rating = "Needs correction"

    if not tips:
        tips.append("Pose looks stable. Keep this alignment and repeat consistently.")

    return "\n".join(
        [
            f"### Posture Rating: **{rating_10}/10** ({rating})",
            "",
            f"- Stance: `{features['stance']}`",
            f"- Torso: `{features['torso_lean']}`",
            f"- Head: `{features['head_tilt']}`",
            f"- Left arm: `{features['left_arm_position']}`, elbow `{features['left_elbow_state']}` ({features['left_elbow_angle']} deg)",
            f"- Right arm: `{features['right_arm_position']}`, elbow `{features['right_elbow_state']}` ({features['right_elbow_angle']} deg)",
            f"- Left knee: `{features['left_knee_state']}` ({features['left_knee_angle']} deg)",
            f"- Right knee: `{features['right_knee_state']}` ({features['right_knee_angle']} deg)",
            "",
            "### Coaching Tips",
            *[f"{i}. {tip}" for i, tip in enumerate(tips, start=1)],
        ]
    )


def _annotate_2d(image_rgb: np.ndarray, kp2d: np.ndarray, scores: np.ndarray) -> np.ndarray:
    vis = image_rgb.copy()

    # Build per-joint colors by body part order
    joint_colors = []
    for part, idxs in BODY_PART_GROUPS.items():
        for _ in idxs:
            joint_colors.append(PART_RGB[part])
    assert len(joint_colors) == len(kp2d)

    for j in range(len(kp2d)):
        if scores[j] < 0.3:
            continue
        x, y = int(kp2d[j, 0]), int(kp2d[j, 1])
        cv2.circle(vis, (x, y), 3, joint_colors[j], -1)
    return vis


def on_analyze_image(image: np.ndarray | None):
    if image is None:
        return None, go.Figure(), "Upload an image first."
    if _model is None:
        return image, go.Figure(), "Load the 2D->3D LoRA model first."

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    try:
        detector = get_detector()
        keypoints, scores = detector(bgr)
    except Exception as exc:
        return image, go.Figure(), f"2D detection failed: {exc}"

    if len(keypoints) == 0:
        return image, go.Figure(), "No person detected."

    # Most confident person
    best = int(np.argmax([s.mean() for s in scores]))
    kp2d = keypoints[best]
    sc = scores[best]
    n_detected = int((sc > 0.3).sum())

    annotated = _annotate_2d(image, kp2d, sc)

    pred_3d, status = _infer_3d_from_2d(kp2d)
    if pred_3d is None:
        return annotated, go.Figure(), (
            f"Detected 2D keypoints: {n_detected}/133\n\n"
            f"3D inference failed: {status}"
        )

    fig = make_pose_figure(pred_3d)
    feedback = _build_coaching_feedback(pred_3d, n_detected)
    info = f"Detected 2D keypoints: {n_detected}/133\n\n{status}\n\n{feedback}"
    return annotated, fig, info


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    with gr.Blocks(title="Pose Coaching Assistant") as app:
        gr.Markdown("# Pose Coaching Assistant (2D -> 3D LoRA)")
        gr.Markdown(
            "Upload a full-body image. The app detects 2D keypoints, predicts 3D pose "
            "with your fine-tuned LoRA model, and returns posture feedback."
        )

        with gr.Row():
            model_path = gr.Textbox(
                label="2D->3D LoRA model path",
                value=str(HF_OUTPUT_DIR),
                scale=4,
            )
            load_btn = gr.Button("Load Model", scale=1)
            load_status = gr.Textbox(label="Model status", interactive=False, scale=2)
        load_btn.click(fn=load_model_ui, inputs=model_path, outputs=load_status)

        with gr.Row():
            image_input = gr.Image(label="Upload image", type="numpy")
            image_annotated = gr.Image(label="Detected 2D keypoints")

        analyze_btn = gr.Button("Analyze Posture")
        pose_plot = gr.Plot(label="Predicted 3D pose")
        feedback_md = gr.Markdown()

        analyze_btn.click(
            fn=on_analyze_image,
            inputs=image_input,
            outputs=[image_annotated, pose_plot, feedback_md],
        )

    return app


if __name__ == "__main__":
    build_app().launch()
