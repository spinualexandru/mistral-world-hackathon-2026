"""Gradio demo: interactive 3D pose viewer with optional model inference."""

from __future__ import annotations

import json
import os
import re
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import plotly.graph_objects as go

from config import (
    ALL_JOINTS,
    BODY_PART_GROUPS,
    COORD_MAX,
    COORD_MIN,
    HF_MODEL_NAME,
    HF_OUTPUT_DIR,
    NUM_JOINTS,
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
JOINT_PARTS: list[str] = []
for _part, _indices in BODY_PART_GROUPS.items():
    for _ in _indices:
        JOINT_COLORS.append(PART_COLORS[_part])
        JOINT_PARTS.append(_part)
# Ensure correct ordering (BODY_PART_GROUPS is contiguous 0-132)
assert len(JOINT_COLORS) == 133
assert len(JOINT_PARTS) == 133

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

_MAX_NEW_TOKENS_2D = int(os.getenv("POSE_DEMO_MAX_NEW_TOKENS_2D", "1200"))
_MAX_NEW_TOKENS_TEXT3D = int(os.getenv("POSE_DEMO_MAX_NEW_TOKENS_TEXT3D", "900"))
_INFER_CACHE_CAP = int(os.getenv("POSE_DEMO_INFER_CACHE_CAP", "256"))
_MAX_NEW_TOKENS_2D_RETRY = int(os.getenv("POSE_DEMO_MAX_NEW_TOKENS_2D_RETRY", "1400"))
_MAX_NEW_TOKENS_TEXT3D_RETRY = int(os.getenv("POSE_DEMO_MAX_NEW_TOKENS_TEXT3D_RETRY", "1200"))
_MAX_NEW_TOKENS_2D_FINAL = int(os.getenv("POSE_DEMO_MAX_NEW_TOKENS_2D_FINAL", "2200"))
_MAX_NEW_TOKENS_TEXT3D_FINAL = int(os.getenv("POSE_DEMO_MAX_NEW_TOKENS_TEXT3D_FINAL", "1700"))
_FINAL_RETRY_MIN_DELTA = int(os.getenv("POSE_DEMO_FINAL_RETRY_MIN_DELTA", "4"))
_HARD_STOP_JOINT_FLOOR = int(os.getenv("POSE_DEMO_HARD_STOP_JOINT_FLOOR", "30"))
_ENABLE_COMPLETION_PASS = os.getenv("POSE_DEMO_ENABLE_COMPLETION_PASS", "0").strip().lower() in {
    "1", "true", "yes", "y", "on"
}
_MIN_JOINTS_TO_STOP = max(
    1,
    min(
        len(ALL_JOINTS),
        int(os.getenv("POSE_DEMO_MIN_JOINTS_TO_STOP", "120")),
    ),
)
_VALID_JOINTS = set(ALL_JOINTS)
_JOINT_TO_IDX = {name: i for i, name in enumerate(ALL_JOINTS)}
_JOINT_LINE_RE = re.compile(r"^(\w[\w\d_]*)\s*:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$")
_JOINT_TRIPLE_RE = re.compile(r"(\w[\w\d_]*)\s*[:=]?\s*(-?\d{1,4})\s+(-?\d{1,4})\s+(-?\d{1,4})")
_inference_cache: "OrderedDict[tuple[int, str], str]" = OrderedDict()
def _cache_get(model, user_content: str) -> str | None:
    key = (id(model), user_content)
    val = _inference_cache.get(key)
    if val is not None:
        _inference_cache.move_to_end(key)
    return val


def _cache_put(model, user_content: str, value: str) -> None:
    key = (id(model), user_content)
    _inference_cache[key] = value
    _inference_cache.move_to_end(key)
    while len(_inference_cache) > _INFER_CACHE_CAP:
        _inference_cache.popitem(last=False)


def _clear_inference_cache() -> None:
    _inference_cache.clear()


def _model_torch_device(model):
    device = getattr(model, "device", None)
    if device is not None:
        return device
    try:
        return next(model.parameters()).device
    except Exception:
        return "cpu"


def _model_device(model) -> str:
    try:
        return str(_model_torch_device(model))
    except Exception:
        return "unknown"


def _normalize_joint_name(raw_name: str) -> str | None:
    name = raw_name.strip().lower()
    if name in _VALID_JOINTS:
        return name

    # Absolute index aliases: joint_91 / kp132 / index_45 -> canonical joint name.
    m = re.fullmatch(r"(?:joint|kp|idx|index)_?(\d{1,3})", name)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < len(ALL_JOINTS):
            return ALL_JOINTS[idx]

    # Common hand aliases seen in free-form outputs: left_14 / right_3 / lhand_7 / rh12
    m = re.fullmatch(r"(?:left_hand|lefthand|lhand|hand_l|lh|left)_?(\d{1,2})", name)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < 21:
            return f"left_hand_{idx}"
    m = re.fullmatch(r"(?:right_hand|righthand|rhand|hand_r|rh|right)_?(\d{1,2})", name)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < 21:
            return f"right_hand_{idx}"

    # Generic side+index aliases with optional suffix:
    #   left_20_eye, right_74, left85, right_112_face, ...
    m = re.fullmatch(r"(left|right)_?(\d{1,3})(?:_([a-z]+))?", name)
    if m:
        side = m.group(1)
        idx = int(m.group(2))
        suffix = m.group(3) or ""

        # WholeBody absolute index aliases.
        if 0 <= idx < len(ALL_JOINTS):
            if idx >= 112 and side == "right":
                return f"right_hand_{idx - 112}"
            if 91 <= idx <= 111 and side == "left":
                return f"left_hand_{idx - 91}"
            if 23 <= idx <= 90:
                return f"face_{idx - 23}"

        # Explicit facial hints from suffix.
        if suffix in {"eye", "brow", "eyebrow", "nose", "mouth", "lip", "jaw", "face"}:
            if 0 <= idx < 68:
                return f"face_{idx}"
            if 23 <= idx <= 90:
                return f"face_{idx - 23}"

        # Side-index without suffix:
        # - low indices are usually hand aliases;
        # - mid indices often represent face landmarks.
        if 0 <= idx < 21:
            return f"{side}_hand_{idx}"
        if 21 <= idx < 68:
            return f"face_{idx}"
        if 23 <= idx <= 90:
            return f"face_{idx - 23}"

    # Face aliases: face12 / face_12
    m = re.fullmatch(r"face_?(\d{1,2})", name)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < 68:
            return f"face_{idx}"

    return None


def _extract_joint_triples(text: str) -> dict[str, tuple[int, int, int]]:
    triples: dict[str, tuple[int, int, int]] = {}
    for m in _JOINT_TRIPLE_RE.finditer(text):
        name = _normalize_joint_name(m.group(1))
        if name is None:
            continue
        x = int(np.clip(int(m.group(2)), 0, 255))
        y = int(np.clip(int(m.group(3)), 0, 255))
        z = int(np.clip(int(m.group(4)), 0, 255))
        triples[name] = (x, y, z)
    return triples


def _extract_joint_triples_strict(
    text: str,
    allowed_names: set[str],
) -> dict[str, tuple[int, int, int]]:
    """Parse only exact joint names from `allowed_names` (no fuzzy alias mapping)."""
    triples: dict[str, tuple[int, int, int]] = {}
    for m in _JOINT_TRIPLE_RE.finditer(text):
        name = m.group(1).strip().lower()
        if name not in allowed_names:
            continue
        x = int(np.clip(int(m.group(2)), 0, 255))
        y = int(np.clip(int(m.group(3)), 0, 255))
        z = int(np.clip(int(m.group(4)), 0, 255))
        triples[name] = (x, y, z)
    return triples


def _count_unique_joints(text: str) -> int:
    return len(_extract_joint_triples(text))


def _generate_with_stats(model, tokenizer, inputs, prompt_len: int, max_new_tokens: int, tag: str):
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
    }
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        gen_kwargs["pad_token_id"] = eos

    t0 = time.time()
    outputs = model.generate(**inputs, **gen_kwargs)
    elapsed = time.time() - t0
    generated = outputs[0][prompt_len:]
    text = tokenizer.decode(generated, skip_special_tokens=True)
    n_tokens = int(generated.shape[0])
    n_joints = _count_unique_joints(text)
    print(
        f"  {tag} [{_model_device(model)}]: {n_tokens} tokens in "
        f"{elapsed:.1f}s ({n_tokens / max(elapsed, 0.1):.1f} tok/s), joints={n_joints}"
    )
    return text, n_joints


def _generate_from_messages(model, text_tok, messages: list[dict], max_new_tokens: int, tag: str):
    input_text = text_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = text_tok(input_text, return_tensors="pt").to(_model_torch_device(model))
    prompt_len = int(inputs["input_ids"].shape[1])
    return _generate_with_stats(model, text_tok, inputs, prompt_len, max_new_tokens, tag)


def _missing_joint_completion_user(user_content: str, missing_names: list[str]) -> str:
    missing_block = "\n".join(missing_names)
    return (
        "The previous answer missed joints.\n"
        "Output ONLY the missing joints listed below.\n"
        "Use exact names and format: joint_name: bx by bz\n"
        "No extra text.\n\n"
        f"Missing joints ({len(missing_names)}):\n{missing_block}\n\n"
        "2D input:\n"
        f"{user_content}"
    )


def _triples_to_text(triples: dict[str, tuple[int, int, int]]) -> str:
    lines = []
    for name in ALL_JOINTS:
        xyz = triples.get(name)
        if xyz is None:
            continue
        lines.append(f"{name}: {xyz[0]} {xyz[1]} {xyz[2]}")
    return "\n".join(lines)


def _load_unsloth(name_or_path: str):
    """Load a model via unsloth. Returns (model, tokenizer)."""
    from unsloth import FastVisionModel

    load_kwargs = {"load_in_4bit": True}
    try:
        import torch
        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            load_kwargs["device_map"] = "auto"
    except Exception:
        pass

    try:
        model, tokenizer = FastVisionModel.from_pretrained(name_or_path, **load_kwargs)
    except TypeError:
        # Older Unsloth versions may not accept device_map.
        load_kwargs.pop("device_map", None)
        model, tokenizer = FastVisionModel.from_pretrained(name_or_path, **load_kwargs)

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
        _clear_inference_cache()
        return f"LoRA model loaded from {p} (device: {_model_device(_lora_model)})"
    except Exception as e:
        _lora_model, _lora_tokenizer = None, None
        _clear_inference_cache()
        return f"Failed: {e}"


def load_base_model(model_name: str) -> str:
    global _base_model, _base_tokenizer
    model_name = model_name.strip()
    if not model_name:
        return "No model name provided."
    try:
        _base_model, _base_tokenizer = _load_unsloth(model_name)
        _clear_inference_cache()
        return f"Base model loaded: {model_name} (device: {_model_device(_base_model)})"
    except Exception as e:
        _base_model, _base_tokenizer = None, None
        _clear_inference_cache()
        return f"Failed: {e}"


def _get_text_tokenizer(processor):
    """Extract the raw text tokenizer from a processor or tokenizer."""
    # FastVisionModel returns a processor for vision models — we need the
    # inner tokenizer for text-only inference to avoid image parsing.
    if hasattr(processor, "tokenizer"):
        return processor.tokenizer
    return processor


def _run_inference_on(
    model, tokenizer, user_content: str, *, allow_retry: bool = True, tag: str = "2D inference"
) -> str | None:
    """Run inference with a specific model/tokenizer pair."""
    if model is None or tokenizer is None:
        return None
    cached = _cache_get(model, user_content)
    if cached is not None:
        return cached

    text_tok = _get_text_tokenizer(tokenizer)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    text, _ = _generate_from_messages(
        model, text_tok, messages, _MAX_NEW_TOKENS_2D, tag
    )
    raw_blocks: list[tuple[str, str]] = [("PASS1", text)]
    best_triples = _extract_joint_triples(text)
    best_joints = len(best_triples)
    initial_joints = best_joints

    if (
        allow_retry
        and _ENABLE_COMPLETION_PASS
        and best_joints < _MIN_JOINTS_TO_STOP
        and _MAX_NEW_TOKENS_2D_RETRY > _MAX_NEW_TOKENS_2D
    ):
        missing = [name for name in ALL_JOINTS if name not in best_triples]
        completion_user = _missing_joint_completion_user(user_content, missing)
        completion_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": completion_user},
        ]
        text_retry, _ = _generate_from_messages(
            model, text_tok, completion_messages, _MAX_NEW_TOKENS_2D_RETRY, f"{tag} completion"
        )
        raw_blocks.append(("COMPLETION_RETRY", text_retry))
        merged = dict(best_triples)
        recovered = _extract_joint_triples_strict(text_retry, set(missing))
        merged.update(recovered)
        merged_joints = len(merged)
        print(
            f"  {tag} completion retry recovered={len(recovered)} "
            f"merged joints={merged_joints}"
        )
        if merged_joints > best_joints:
            best_triples = merged
            best_joints = merged_joints

    progressed = (best_joints - initial_joints) >= _FINAL_RETRY_MIN_DELTA
    if (
        allow_retry
        and _ENABLE_COMPLETION_PASS
        and best_joints >= _HARD_STOP_JOINT_FLOOR
        and progressed
        and best_joints < _MIN_JOINTS_TO_STOP
        and _MAX_NEW_TOKENS_2D_FINAL > _MAX_NEW_TOKENS_2D_RETRY
    ):
        missing = [name for name in ALL_JOINTS if name not in best_triples]
        completion_user = _missing_joint_completion_user(user_content, missing)
        completion_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": completion_user},
        ]
        text_final, _ = _generate_from_messages(
            model, text_tok, completion_messages, _MAX_NEW_TOKENS_2D_FINAL, f"{tag} completion final"
        )
        raw_blocks.append(("COMPLETION_FINAL", text_final))
        merged = dict(best_triples)
        recovered = _extract_joint_triples_strict(text_final, set(missing))
        merged.update(recovered)
        merged_joints = len(merged)
        print(
            f"  {tag} completion final recovered={len(recovered)} "
            f"merged joints={merged_joints}"
        )
        if merged_joints > best_joints:
            best_triples = merged
            best_joints = merged_joints

    if best_triples:
        canonical = _triples_to_text(best_triples)
    else:
        canonical = text

    packed_lines = ["=== CANONICAL_MERGED ===", canonical]
    for label, raw in raw_blocks:
        packed_lines.append(f"\n=== {label}_RAW ===")
        packed_lines.append((raw or "").strip() or "(empty)")
    best_text = "\n".join(packed_lines)
    _cache_put(model, user_content, best_text)
    return best_text


def run_lora_inference(user_content: str) -> str | None:
    return _run_inference_on(
        _lora_model, _lora_tokenizer, user_content, allow_retry=True, tag="LoRA 2D inference"
    )


def run_base_inference(user_content: str) -> str | None:
    return _run_inference_on(
        _base_model, _base_tokenizer, user_content, allow_retry=False, tag="Base 2D inference"
    )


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
        _clear_inference_cache()
        return f"Text3D model loaded from {p} (device: {_model_device(_text3d_model)})"
    except Exception as e:
        _text3d_model, _text3d_tokenizer = None, None
        _clear_inference_cache()
        return f"Failed: {e}"


def _run_text3d_inference(user_content: str) -> str | None:
    """Run inference using the text3d model with TEXT3D_SYSTEM_PROMPT."""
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
    inputs = text_tok(input_text, return_tensors="pt").to(_model_torch_device(_text3d_model))
    prompt_len = int(inputs["input_ids"].shape[1])

    full_text, n_joints = _generate_with_stats(
        _text3d_model,
        text_tok,
        inputs,
        prompt_len,
        _MAX_NEW_TOKENS_TEXT3D,
        "Text3D inference",
    )
    best_text = full_text
    best_joints = n_joints
    if n_joints < _MIN_JOINTS_TO_STOP and _MAX_NEW_TOKENS_TEXT3D_RETRY > _MAX_NEW_TOKENS_TEXT3D:
        full_text_retry, n_joints_retry = _generate_with_stats(
            _text3d_model,
            text_tok,
            inputs,
            prompt_len,
            _MAX_NEW_TOKENS_TEXT3D_RETRY,
            "Text3D retry",
        )
        if n_joints_retry > best_joints:
            best_text = full_text_retry
            best_joints = n_joints_retry
    progressed = (best_joints - n_joints) >= _FINAL_RETRY_MIN_DELTA
    if (
        best_joints >= _HARD_STOP_JOINT_FLOOR
        and progressed
        and best_joints < _MIN_JOINTS_TO_STOP
        and _MAX_NEW_TOKENS_TEXT3D_FINAL > _MAX_NEW_TOKENS_TEXT3D_RETRY
    ):
        full_text_final, n_joints_final = _generate_with_stats(
            _text3d_model,
            text_tok,
            inputs,
            prompt_len,
            _MAX_NEW_TOKENS_TEXT3D_FINAL,
            "Text3D final",
        )
        if n_joints_final > best_joints:
            best_text = full_text_final
            best_joints = n_joints_final

    # Trim after last valid joint line to discard garbage
    lines = best_text.splitlines()
    last_valid = -1
    for i, line in enumerate(lines):
        if _JOINT_LINE_RE.match(line.strip()):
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

_PART_VIS_THRESH = {
    "body": float(os.getenv("POSE_DEMO_BODY_VIS_THR", "0.25")),
    "feet": float(os.getenv("POSE_DEMO_FEET_VIS_THR", "0.30")),
    "face": float(os.getenv("POSE_DEMO_FACE_VIS_THR", "0.30")),
    "left_hand": float(os.getenv("POSE_DEMO_HAND_VIS_THR", "0.30")),
    "right_hand": float(os.getenv("POSE_DEMO_HAND_VIS_THR", "0.30")),
}
_EDGE_OUTLIER_FACTOR = float(os.getenv("POSE_DEMO_EDGE_OUTLIER_FACTOR", "3.2"))
_POSE_SMOOTH_ITERS = int(os.getenv("POSE_DEMO_SMOOTH_ITERS", "6"))
_POSE_SMOOTH_ALPHA = float(os.getenv("POSE_DEMO_SMOOTH_ALPHA", "0.42"))
_POSE_EXTREMITY_MAX_FACTOR = float(os.getenv("POSE_DEMO_EXTREMITY_MAX_FACTOR", "2.6"))
_BODY_REF_EDGES = [
    (5, 6), (5, 11), (6, 12), (11, 12),  # torso box
    (5, 7), (7, 9), (6, 8), (8, 10),     # arms
    (11, 13), (13, 15), (12, 14), (14, 16),  # legs
]
_BODY_ANCHOR_JOINTS = {0, 5, 6, 9, 10, 11, 12, 15, 16}


def _visibility_mask_from_2d_scores(scores: np.ndarray) -> np.ndarray:
    """Visibility from detector confidence; hides noisy face/hands/feet first."""
    mask = np.ones(len(scores), dtype=bool)
    for part, indices in BODY_PART_GROUPS.items():
        thr = _PART_VIS_THRESH[part]
        part_scores = scores[indices]
        part_mask = part_scores >= thr
        if part in {"left_hand", "right_hand"} and int(part_mask.sum()) < 4:
            part_mask[:] = False
        if part == "face" and int(part_mask.sum()) < 8:
            part_mask[:] = False
        mask[indices] = part_mask

    # Keep core body anchors unless confidence is extremely low.
    for idx in [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]:
        if scores[idx] >= 0.10:
            mask[idx] = True
    return mask


def _refine_visibility_with_geometry(
    coords: np.ndarray,
    base_mask: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    """Hide extremity joints that create implausibly long bones."""
    mask = base_mask.copy()
    ref_lengths = []
    for i, j in _BODY_REF_EDGES:
        if mask[i] and mask[j]:
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if d > 1e-6:
                ref_lengths.append(d)
    if not ref_lengths:
        return mask

    torso_scale = float(np.median(ref_lengths))
    edge_limit = max(0.08, _EDGE_OUTLIER_FACTOR * torso_scale)
    extremity_parts = {"feet", "left_hand", "right_hand", "face"}

    for _ in range(2):
        changed = False
        for i, j in SKELETON_EDGES:
            if not (mask[i] and mask[j]):
                continue
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if d <= edge_limit:
                continue

            pi, pj = JOINT_PARTS[i], JOINT_PARTS[j]
            drop = None
            if pi == "body" and pj in extremity_parts:
                drop = j
            elif pj == "body" and pi in extremity_parts:
                drop = i
            elif pi in extremity_parts and pj in extremity_parts:
                drop = i if scores[i] < scores[j] else j
            if drop is None:
                continue
            if not mask[drop]:
                continue
            mask[drop] = False
            changed = True
        if not changed:
            break
    return mask


def _complete_missing_with_2d_prior(
    coords: np.ndarray,
    parsed_mask: np.ndarray,
    kp2d_norm: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Backfill missing joints from 2D with local-depth priors for demo preview."""
    n = len(coords)
    out = coords.copy()
    mask = np.asarray(parsed_mask, dtype=bool).copy()
    if len(mask) != n:
        mask = np.zeros(n, dtype=bool)

    # Approximate 3D XY from normalized image coordinates.
    # 2D is [0,1]; map to about [-1.1, 1.1] in normalized 3D space.
    xy = (kp2d_norm - 0.5) * 2.2

    # Build adjacency for local depth transfer.
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in SKELETON_EDGES:
        if i >= n or j >= n:
            continue
        adj[i].append(j)
        adj[j].append(i)

    # Root depth from hips if present; else median of parsed depths; else 0.
    root_z = 0.0
    hip_idx = [11, 12]
    hip_depths = [out[i, 2] for i in hip_idx if i < n and mask[i]]
    if hip_depths:
        root_z = float(np.mean(hip_depths))
    elif mask.any():
        root_z = float(np.median(out[mask, 2]))

    # Fill only joints with decent 2D confidence.
    for j in range(n):
        if mask[j]:
            continue
        part = JOINT_PARTS[j]
        min_score = 0.20 if part == "body" else 0.30
        if scores[j] < min_score:
            continue

        # Local depth from parsed neighbors.
        neigh = [k for k in adj[j] if mask[k]]
        if neigh:
            z = float(np.mean(out[neigh, 2]))
        else:
            z = root_z

        out[j, 0] = float(xy[j, 0])
        out[j, 1] = float(xy[j, 1])
        out[j, 2] = z
        mask[j] = True

    return out, mask


def _select_parent_child(i: int, j: int, scores: np.ndarray | None = None) -> tuple[int, int]:
    """Pick a stable parent and a potentially noisy child for edge correction."""
    pi, pj = JOINT_PARTS[i], JOINT_PARTS[j]
    if pi == "body" and pj != "body":
        return i, j
    if pj == "body" and pi != "body":
        return j, i
    if scores is not None and scores[i] != scores[j]:
        return (i, j) if scores[i] >= scores[j] else (j, i)
    return (i, j) if i < j else (j, i)


def _smooth_pose_preview(
    coords: np.ndarray,
    visible_mask: np.ndarray | None = None,
    scores: np.ndarray | None = None,
) -> np.ndarray:
    """Post-process preview: Laplacian graph smoothing + extremity length clipping."""
    n = len(coords)
    out = coords.copy()
    vis = np.ones(n, dtype=bool) if visible_mask is None else np.asarray(visible_mask, dtype=bool)

    # Build adjacency graph from skeleton edges.
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in SKELETON_EDGES:
        if i >= n or j >= n:
            continue
        if not (vis[i] and vis[j]):
            continue
        adj[i].append(j)
        adj[j].append(i)

    # Graph/Laplacian smoothing on non-anchor joints.
    alpha = float(np.clip(_POSE_SMOOTH_ALPHA, 0.0, 0.95))
    iters = max(0, _POSE_SMOOTH_ITERS)
    for _ in range(iters):
        nxt = out.copy()
        for i in range(n):
            if not vis[i]:
                continue
            if i in _BODY_ANCHOR_JOINTS:
                continue
            if not adj[i]:
                continue
            neigh_mean = np.mean(out[adj[i]], axis=0)
            part = JOINT_PARTS[i]
            part_alpha = alpha if part == "body" else min(0.85, alpha + 0.12)
            nxt[i] = (1.0 - part_alpha) * out[i] + part_alpha * neigh_mean
        out = nxt

    # Clamp implausible extremity edge lengths relative to torso scale.
    ref_lengths = []
    for i, j in _BODY_REF_EDGES:
        if i >= n or j >= n:
            continue
        if not (vis[i] and vis[j]):
            continue
        d = float(np.linalg.norm(out[i] - out[j]))
        if d > 1e-6:
            ref_lengths.append(d)
    if ref_lengths:
        torso_scale = float(np.median(ref_lengths))
        max_edge = max(0.07, _POSE_EXTREMITY_MAX_FACTOR * torso_scale)
        extremity_parts = {"feet", "left_hand", "right_hand", "face"}
        for _ in range(2):
            changed = False
            for i, j in SKELETON_EDGES:
                if i >= n or j >= n:
                    continue
                if not (vis[i] and vis[j]):
                    continue
                pi, pj = JOINT_PARTS[i], JOINT_PARTS[j]
                if pi == "body" and pj == "body":
                    continue
                if pi not in extremity_parts and pj not in extremity_parts:
                    continue

                dvec = out[j] - out[i]
                d = float(np.linalg.norm(dvec))
                if d <= max_edge or d < 1e-8:
                    continue
                parent, child = _select_parent_child(i, j, scores)
                pv = out[parent]
                cv = out[child]
                v = cv - pv
                ln = float(np.linalg.norm(v))
                if ln < 1e-8:
                    continue
                out[child] = pv + (v / ln) * max_edge
                changed = True
            if not changed:
                break
    return out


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
    visible_mask: np.ndarray | None = None,
) -> list:
    """Build Mesh3d + Scatter3d traces for a stick-figure skeleton.

    Args:
        coords: (133, 3) joint coordinates.
        joint_errors: optional (133,) per-joint error for heatmap coloring.
        opacity: mesh opacity (use < 1.0 for ghost/GT overlay).
        ghost: if True, render in uniform translucent gray.
    """
    coords = _h3wb_to_plotly(coords)
    if visible_mask is None:
        visible_mask = np.ones(len(coords), dtype=bool)
    else:
        visible_mask = np.asarray(visible_mask, dtype=bool)
        if len(visible_mask) != len(coords):
            visible_mask = np.ones(len(coords), dtype=bool)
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
            if not visible_mask[idx]:
                continue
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
        if not (visible_mask[i] and visible_mask[j]):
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
    face_vis = [j for j in face_idx if visible_mask[j]]
    if ghost:
        face_color = "lightgray"
        face_opacity = 0.2
    elif joint_errors is not None:
        face_max = float(np.percentile(joint_errors, 95))
        face_color = [_error_to_rgb(joint_errors[j], face_max) for j in face_vis]
        face_opacity = 0.8
    else:
        face_color = "lightgray"
        face_opacity = 0.6
    if face_vis:
        traces.append(go.Scatter3d(
            x=coords[face_vis, 0],
            y=coords[face_vis, 1],
            z=coords[face_vis, 2],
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


def make_3d_figure(
    coords: np.ndarray,
    title: str = "",
    visible_mask: np.ndarray | None = None,
) -> go.Figure:
    """Stick-figure 3D mesh from (133, 3) coords."""
    fig = go.Figure(data=_build_mesh_traces(coords, visible_mask=visible_mask))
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
    left_visible_mask: np.ndarray | None = None,
    right_visible_mask: np.ndarray | None = None,
) -> go.Figure:
    """Side-by-side stick-figure skeletons. Either side can be None."""
    from plotly.subplots import make_subplots

    if left is not None and right is None:
        return make_3d_figure(left, title=left_title, visible_mask=left_visible_mask)
    if left is None and right is not None:
        return make_3d_figure(right, title=right_title, visible_mask=right_visible_mask)
    if left is None and right is None:
        return go.Figure()

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=[left_title, right_title],
    )
    for trace in _build_mesh_traces(left, visible_mask=left_visible_mask):
        fig.add_trace(trace, row=1, col=1)
    for trace in _build_mesh_traces(right, visible_mask=right_visible_mask):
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
    pred_visible_mask: np.ndarray | None = None,
) -> go.Figure:
    """Overlay prediction (error-colored) and GT (ghost) in the same 3D scene."""
    joint_errors = np.linalg.norm(pred - gt, axis=1)
    traces = []
    traces.extend(_build_mesh_traces(gt, ghost=True, opacity=0.4))
    traces.extend(_build_mesh_traces(pred, joint_errors=joint_errors, visible_mask=pred_visible_mask))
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


def _parse_raw_3d_output(raw: str | None) -> tuple[np.ndarray | None, str, np.ndarray | None]:
    """Parse raw model text into 3D coords, status and parsed-mask."""
    if raw is None:
        return None, "model not loaded", None

    triples = _extract_joint_triples(raw)
    n_unique = len(triples)
    min_required = max(8, int(NUM_JOINTS * 0.1))  # lenient for demo preview
    if n_unique < min_required:
        n_lines = len(raw.strip().splitlines())
        snippet = raw[:300].replace("\n", " ")
        return None, (
            f"invalid output — {n_unique} unique joints parsed "
            f"from {n_lines} lines ({len(raw)} chars)\n\n"
            f"First 300 chars: `{snippet}`"
        ), None

    bins = np.zeros((NUM_JOINTS, 3), dtype=int)
    parsed_mask = np.zeros(NUM_JOINTS, dtype=bool)
    for name, xyz in triples.items():
        idx = _JOINT_TO_IDX[name]
        bins[idx] = xyz
        parsed_mask[idx] = True

    coords = dequantize_array(bins, vmin=COORD_MIN, vmax=COORD_MAX)
    return coords, f"ok ({n_unique}/133 joints)", parsed_mask


def _run_and_parse_with_raw(
    run_fn,
    user_content: str,
) -> tuple[np.ndarray | None, str, np.ndarray | None, str | None]:
    """Run inference and parse, returning raw output for debugging."""
    try:
        raw = run_fn(user_content)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, f"crashed, invalid output ({type(e).__name__}: {e})", None, None
    coords, status, parsed_mask = _parse_raw_3d_output(raw)
    return coords, status, parsed_mask, raw


def _infer_and_parse(
    run_fn,
    user_content: str,
) -> tuple[np.ndarray | None, str, np.ndarray | None]:
    """Run inference → robust parse → dequantize. Returns (coords_3d, status, parsed_mask)."""
    coords, status, parsed_mask, _ = _run_and_parse_with_raw(run_fn, user_content)
    return coords, status, parsed_mask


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
    base_3d, base_status, base_mask = _infer_and_parse(run_base_inference, s["user_content"])
    lora_3d, lora_status, lora_mask = _infer_and_parse(run_lora_inference, s["user_content"])

    # GT figure (always shown)
    gt_fig = make_3d_figure(gt_3d, title="Ground Truth")

    # Overlay figure — show best available prediction over GT
    pred_3d = lora_3d if lora_3d is not None else base_3d
    pred_mask = lora_mask if lora_3d is not None else base_mask
    if pred_3d is not None:
        ovl_fig = overlay_figure(
            pred_3d,
            gt_3d,
            title="Prediction vs GT (error heatmap)",
            pred_visible_mask=pred_mask,
        )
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

    base_3d, base_status, _ = _infer_and_parse(run_base_inference, text)
    lora_3d, lora_status, _ = _infer_and_parse(run_lora_inference, text)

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
        return None, go.Figure(), go.Figure(), "Upload an image.", ""

    # Detect 2D wholebody keypoints
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    try:
        detector = get_wholebody()
        keypoints, scores = detector(bgr)
    except Exception as e:
        return image, go.Figure(), go.Figure(), f"Detection failed: {e}", ""

    if len(keypoints) == 0:
        return image, go.Figure(), go.Figure(), "No person detected in image.", ""

    # Pick most-confident person
    best = int(np.argmax([s.mean() for s in scores]))
    kp2d = keypoints[best]   # (133, 2) pixel coords
    sc = scores[best]         # (133,)

    annotated = draw_keypoints_on_image(image, kp2d, sc)

    if _lora_model is None and _base_model is None:
        return annotated, go.Figure(), go.Figure(), (
            f"Detected {int((sc > 0.3).sum())}/133 keypoints (score > 0.3).\n\n"
            "Load a model to get 3D prediction."
        ), ""

    # Normalize → format → infer both
    kp2d_norm = normalize_2d(kp2d)
    user_content = format_2d_input(kp2d_norm)

    base_3d, base_status, base_parsed_mask, base_raw = _run_and_parse_with_raw(
        run_base_inference, user_content
    )
    lora_3d, lora_status, lora_parsed_mask, lora_raw = _run_and_parse_with_raw(
        run_lora_inference, user_content
    )

    base_vis_mask = None
    lora_vis_mask = None
    score_vis_mask = _visibility_mask_from_2d_scores(sc)
    if base_3d is not None:
        base_vis_mask = score_vis_mask.copy()
        if base_parsed_mask is not None:
            base_vis_mask &= base_parsed_mask
        base_vis_mask = _refine_visibility_with_geometry(base_3d, base_vis_mask, sc)
    if lora_3d is not None:
        lora_vis_mask = score_vis_mask.copy()
        if lora_parsed_mask is not None:
            lora_vis_mask &= lora_parsed_mask
        lora_vis_mask = _refine_visibility_with_geometry(lora_3d, lora_vis_mask, sc)

    fig = comparison_figure(
        base_3d, lora_3d,
        left_title="Base Model", right_title="LoRA Fine-tuned",
        left_visible_mask=base_vis_mask,
        right_visible_mask=lora_vis_mask,
    )

    smooth_fig = go.Figure()
    if lora_3d is not None:
        raw_mask = (
            lora_parsed_mask.copy()
            if lora_parsed_mask is not None
            else np.ones(len(lora_3d), dtype=bool)
        )
        completed, completed_mask = _complete_missing_with_2d_prior(
            lora_3d,
            raw_mask,
            kp2d_norm,
            sc,
        )
        completed_vis = score_vis_mask.copy() & completed_mask
        completed_vis = _refine_visibility_with_geometry(completed, completed_vis, sc)

        smoothed = _smooth_pose_preview(
            completed,
            visible_mask=completed_vis,
            scores=sc,
        )
        smooth_fig = comparison_figure(
            lora_3d,
            smoothed,
            left_title="LoRA raw",
            right_title="LoRA + completion + smoothing",
            left_visible_mask=lora_vis_mask,
            right_visible_mask=completed_vis,
        )

    n_det = int((sc > 0.3).sum())
    lines = [f"Detected {n_det}/133 keypoints (score > 0.3)"]
    if base_3d is not None:
        lines.append("**Base model:** produced 3D pose")
        lines.append(f"Base visible joints: {int(base_vis_mask.sum())}/133")
    else:
        lines.append(f"**Base model:** {base_status}")
    if lora_3d is not None:
        lines.append("**LoRA fine-tuned:** produced 3D pose")
        if lora_parsed_mask is not None:
            lines.append(f"LoRA parsed joints: {int(lora_parsed_mask.sum())}/133")
        lines.append(f"LoRA visible joints: {int(lora_vis_mask.sum())}/133")
        lines.append(
            "Smoothed preview: 2D-prior completion + graph smoothing + extremity length clipping."
        )
    else:
        lines.append(f"**LoRA fine-tuned:** {lora_status}")
    lines.append(
        "_Applied confidence+geometry filtering for extremities; hidden joints are omitted from the 3D mesh._"
    )

    debug_lines = []
    debug_lines.append("=== BASE RAW OUTPUT ===")
    if base_raw is None:
        debug_lines.append("(none)")
    else:
        debug_lines.append(base_raw.strip() or "(empty)")
    debug_lines.append("\n=== LORA RAW OUTPUT ===")
    if lora_raw is None:
        debug_lines.append("(none)")
    else:
        debug_lines.append(lora_raw.strip() or "(empty)")
    debug_lines.append("\n=== PARSE SUMMARY ===")
    debug_lines.append(f"base: {base_status}")
    debug_lines.append(f"lora: {lora_status}")

    return annotated, fig, smooth_fig, "\n\n".join(lines), "\n".join(debug_lines)


def on_text3d_input(description: str):
    """Generate 3D pose from natural language description."""
    if _text3d_model is None:
        return go.Figure(), "Load the Text-to-3D model first."
    if not description.strip():
        return go.Figure(), "Enter a pose description."

    user_content = TEXT3D_USER_PROMPT_PREFIX + description
    pred_3d, status, _ = _infer_and_parse(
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
                plot_img_smooth = gr.Plot(label="LoRA Raw vs Smoothed Preview")
                img_status = gr.Markdown()
                img_debug = gr.Textbox(
                    label="Raw model outputs (debug)",
                    lines=18,
                    max_lines=30,
                )

                img_btn.click(
                    fn=on_image_input,
                    inputs=img_input,
                    outputs=[img_annotated, plot_img, plot_img_smooth, img_status, img_debug],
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
