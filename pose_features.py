"""Extract human-readable pose features from 3D joint coordinates.

Used to generate rich natural language descriptions for the text-to-3D pipeline.
"""

from __future__ import annotations

import numpy as np


def compute_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute angle in degrees at p2 between segments p1-p2 and p3-p2."""
    v1 = p1 - p2
    v2 = p3 - p2
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _classify_angle(angle: float) -> str:
    if angle > 160:
        return "straight"
    if angle > 90:
        return "bent"
    return "acute"


def _arm_position(shoulder: np.ndarray, wrist: np.ndarray) -> str:
    """Classify arm position relative to shoulder.

    H3WB coords: Y = down, Z = forward.
    wrist.Y < shoulder.Y means wrist is higher (Y points down).
    """
    dy = wrist[1] - shoulder[1]  # negative = raised
    dz = wrist[2] - shoulder[2]  # positive = forward

    if dy < -0.3:
        return "overhead"
    if dy < -0.1:
        return "raised"
    if abs(dz) > 0.3 and abs(dy) < 0.15:
        return "forward"
    return "at_side"


def _detect_stance(
    left_hip: np.ndarray,
    right_hip: np.ndarray,
    left_knee: np.ndarray,
    right_knee: np.ndarray,
    left_ankle: np.ndarray,
    right_ankle: np.ndarray,
    left_knee_angle: float,
    right_knee_angle: float,
) -> str:
    """Detect standing / sitting / crouching from leg geometry."""
    # In root-relative coords (root = hip midpoint), hip Y ≈ 0
    # Ankle Y > 0 means ankle is below hips (Y = down) → standing
    avg_ankle_y = (left_ankle[1] + right_ankle[1]) / 2
    avg_knee_y = (left_knee[1] + right_knee[1]) / 2

    both_bent = left_knee_angle < 120 and right_knee_angle < 120

    if both_bent and avg_knee_y < 0.1:
        return "sitting"
    if both_bent:
        return "crouching"
    if avg_ankle_y < -0.2:
        return "lying"
    return "standing"


def _torso_lean(
    nose: np.ndarray,
    hip_mid: np.ndarray,
) -> str:
    """Detect torso lean from nose-to-hip vector.

    H3WB: Y = down, Z = forward. In root-relative coords, hip_mid ≈ origin.
    nose should be above (negative Y) and roughly centered.
    """
    dz = nose[2] - hip_mid[2]
    dy = nose[1] - hip_mid[1]  # should be negative (nose above hips)
    dx = nose[0] - hip_mid[0]

    if abs(dy) < 0.05:
        # Nose at same height as hips — likely lying or very bent
        return "leaning_forward"
    if dz > 0.25:
        return "leaning_forward"
    if dz < -0.2:
        return "leaning_back"
    if abs(dx) > 0.2:
        return "leaning_side"
    return "upright"


def _head_tilt(
    left_ear: np.ndarray,
    right_ear: np.ndarray,
    nose: np.ndarray,
    hip_mid: np.ndarray,
) -> str:
    """Detect head tilt from ear positions and nose direction."""
    ear_dy = left_ear[1] - right_ear[1]
    if ear_dy < -0.05:
        return "tilted_left"
    if ear_dy > 0.05:
        return "tilted_right"
    nose_dy = nose[1] - hip_mid[1]
    if nose_dy > -0.1:
        return "looking_down"
    return "neutral"


def extract_pose_features(coords_3d_norm: np.ndarray) -> dict:
    """Extract human-readable pose features from normalized 3D coordinates.

    Args:
        coords_3d_norm: (133, 3) root-relative, scale-normalized coordinates.

    Returns:
        Dict of pose features.
    """
    # Key joints
    nose = coords_3d_norm[0]
    left_ear, right_ear = coords_3d_norm[3], coords_3d_norm[4]
    l_shoulder, r_shoulder = coords_3d_norm[5], coords_3d_norm[6]
    l_elbow, r_elbow = coords_3d_norm[7], coords_3d_norm[8]
    l_wrist, r_wrist = coords_3d_norm[9], coords_3d_norm[10]
    l_hip, r_hip = coords_3d_norm[11], coords_3d_norm[12]
    l_knee, r_knee = coords_3d_norm[13], coords_3d_norm[14]
    l_ankle, r_ankle = coords_3d_norm[15], coords_3d_norm[16]
    hip_mid = (l_hip + r_hip) / 2

    # Joint angles
    l_knee_angle = compute_angle(l_hip, l_knee, l_ankle)
    r_knee_angle = compute_angle(r_hip, r_knee, r_ankle)
    l_elbow_angle = compute_angle(l_shoulder, l_elbow, l_wrist)
    r_elbow_angle = compute_angle(r_shoulder, r_elbow, r_wrist)

    # Legs apart
    hip_width = np.linalg.norm(l_hip - r_hip)
    ankle_width = np.linalg.norm(l_ankle - r_ankle)
    legs_apart = bool(ankle_width > hip_width * 1.5)

    # Arm symmetry
    l_arm_pos = _arm_position(l_shoulder, l_wrist)
    r_arm_pos = _arm_position(r_shoulder, r_wrist)
    arms_symmetric = l_arm_pos == r_arm_pos

    return {
        "left_knee_angle": round(l_knee_angle, 1),
        "right_knee_angle": round(r_knee_angle, 1),
        "left_elbow_angle": round(l_elbow_angle, 1),
        "right_elbow_angle": round(r_elbow_angle, 1),
        "left_knee_state": _classify_angle(l_knee_angle),
        "right_knee_state": _classify_angle(r_knee_angle),
        "left_elbow_state": _classify_angle(l_elbow_angle),
        "right_elbow_state": _classify_angle(r_elbow_angle),
        "left_arm_position": l_arm_pos,
        "right_arm_position": r_arm_pos,
        "stance": _detect_stance(
            l_hip, r_hip, l_knee, r_knee, l_ankle, r_ankle,
            l_knee_angle, r_knee_angle,
        ),
        "torso_lean": _torso_lean(nose, hip_mid),
        "head_tilt": _head_tilt(left_ear, right_ear, nose, hip_mid),
        "legs_apart": legs_apart,
        "arms_symmetric": arms_symmetric,
    }


def format_pose_features(features: dict) -> str:
    """Format pose features as a concise text block for LLM context."""
    lines = [
        f"Stance: {features['stance']}, torso {features['torso_lean']}",
        f"Left arm: {features['left_arm_position']}, "
        f"elbow {features['left_elbow_state']} ({features['left_elbow_angle']}°)",
        f"Right arm: {features['right_arm_position']}, "
        f"elbow {features['right_elbow_state']} ({features['right_elbow_angle']}°)",
        f"Left leg: knee {features['left_knee_state']} ({features['left_knee_angle']}°)",
        f"Right leg: knee {features['right_knee_state']} ({features['right_knee_angle']}°)",
        f"Head: {features['head_tilt']}",
    ]
    if features["legs_apart"]:
        lines.append("Legs: apart")
    if features["arms_symmetric"]:
        lines.append("Arms: symmetric")
    return "\n".join(lines)
