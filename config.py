"""Project configuration: paths, hyperparameters, joint definitions."""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
JSONL_DIR = OUTPUT_DIR / "jsonl"

TRAIN_JSONL = JSONL_DIR / "train.jsonl"
VAL_JSONL = JSONL_DIR / "val.jsonl"
TEST_JSONL = JSONL_DIR / "test.jsonl"

H3WB_JSON_DIR = DATA_DIR / "json"
H3WB_TRAIN_JSON = H3WB_JSON_DIR / "2Dto3D_train.json"

# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------
NUM_BINS = 256  # number of discrete bins for coordinate quantization
COORD_MIN = -1.5  # expected min after root-relative + scale normalization
COORD_MAX = 1.5  # expected max
COORD_2D_MIN = 0.0
COORD_2D_MAX = 1.0

# ---------------------------------------------------------------------------
# Data splits
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

# ---------------------------------------------------------------------------
# Training — HuggingFace LoRA
# ---------------------------------------------------------------------------
HF_MODEL_NAME = os.getenv("BASE_MODEL", "mistralai/Ministral-8B-Instruct-2410")
HF_LORA_RANK = 16
HF_LORA_ALPHA = 32
HF_LEARNING_RATE = 2e-4
# Hackathon-friendly defaults for 8B on 16GB-class GPUs:
# keep per-device batch small to avoid OOM, preserve effective batch via grad accum.
HF_NUM_EPOCHS = int(os.getenv("HF_NUM_EPOCHS", "3"))
HF_BATCH_SIZE = int(os.getenv("HF_BATCH_SIZE", "1"))
HF_GRADIENT_ACCUMULATION_STEPS = int(os.getenv("HF_GRAD_ACC", "16"))
HF_MAX_SEQ_LENGTH = 4096
HF_OUTPUT_DIR = OUTPUT_DIR / "hf_model"

# Data prep defaults (2D->3D). Use a subset by default for faster iteration.
PREPARE_MAX_SAMPLES_2D = int(os.getenv("PREPARE_MAX_SAMPLES_2D", "3500"))

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
BASE_MODEL_EVAL_SAMPLES = 100  # samples to test base model failure

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a 3D pose estimation model. Given 2D whole-body keypoint "
    "coordinates (x, y in normalized image space), predict the corresponding "
    "3D coordinates (as quantized bin indices). Output one joint per line in "
    "the format: joint_name: bx by bz"
)

USER_PROMPT_PREFIX = "Predict the 3D coordinates for these 2D whole-body keypoints:\n"

# ---------------------------------------------------------------------------
# Prompt template — Text-to-3D
# ---------------------------------------------------------------------------
TEXT3D_SYSTEM_PROMPT = (
    "You are a 3D pose generation model. Given a natural language description "
    "of a human pose or action, generate the corresponding 3D whole-body "
    "coordinates (as quantized bin indices for 133 COCO-WholeBody joints). "
    "Output one joint per line in the format: joint_name: bx by bz"
)

TEXT3D_USER_PROMPT_PREFIX = "Generate the 3D pose for: "

# ---------------------------------------------------------------------------
# Text-to-3D paths & settings
# ---------------------------------------------------------------------------
H3WB_RGB3D_JSON = H3WB_JSON_DIR / "json" / "RGBto3D_train.json"

TEXT3D_JSONL_DIR = JSONL_DIR / "text3d"
TEXT3D_TRAIN_JSONL = TEXT3D_JSONL_DIR / "train.jsonl"
TEXT3D_VAL_JSONL = TEXT3D_JSONL_DIR / "val.jsonl"
TEXT3D_TEST_JSONL = TEXT3D_JSONL_DIR / "test.jsonl"
TEXT3D_DESCRIPTIONS_CACHE = OUTPUT_DIR / "text3d_descriptions.jsonl"

TEXT3D_DESC_MODEL = "mistral-small-latest"

# ---------------------------------------------------------------------------
# H3WB joint names — COCO-WholeBody order (133 keypoints)
# Body (17) + Feet (6) + Face (68) + Left hand (21) + Right hand (21)
# ---------------------------------------------------------------------------
BODY_JOINTS = [
    "nose",                                          # 0
    "left_eye", "right_eye",                         # 1-2
    "left_ear", "right_ear",                         # 3-4
    "left_shoulder", "right_shoulder",               # 5-6
    "left_elbow", "right_elbow",                     # 7-8
    "left_wrist", "right_wrist",                     # 9-10
    "left_hip", "right_hip",                         # 11-12
    "left_knee", "right_knee",                       # 13-14
    "left_ankle", "right_ankle",                     # 15-16
]

FEET_JOINTS = [
    "left_big_toe", "left_small_toe", "left_heel",  # 17-19
    "right_big_toe", "right_small_toe", "right_heel",  # 20-22
]

FACE_JOINTS = [f"face_{i}" for i in range(68)]      # 23-90

LEFT_HAND_JOINTS = [f"left_hand_{i}" for i in range(21)]   # 91-111
RIGHT_HAND_JOINTS = [f"right_hand_{i}" for i in range(21)] # 112-132

# Root joint for centering = midpoint of left_hip (11) and right_hip (12)
ROOT_JOINT_INDICES = (11, 12)

ALL_JOINTS = BODY_JOINTS + FEET_JOINTS + FACE_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS
NUM_JOINTS = len(ALL_JOINTS)  # 133

# Body-part groups for per-part evaluation
BODY_PART_GROUPS = {
    "body": list(range(0, 17)),
    "feet": list(range(17, 23)),
    "face": list(range(23, 91)),
    "left_hand": list(range(91, 112)),
    "right_hand": list(range(112, 133)),
}

# ---------------------------------------------------------------------------
# Skeleton edges — COCO-WholeBody bone connections for 3D visualization
# Face points (23-90) are scatter-only (too dense for lines)
# ---------------------------------------------------------------------------

# Body edges (17 joints: 0-16)
_BODY_EDGES = [
    # Head
    (0, 1), (0, 2), (1, 3), (2, 4),            # nose↔eyes↔ears
    # Torso
    (5, 6), (5, 11), (6, 12), (11, 12),         # shoulders↔hips
    # Arms
    (5, 7), (7, 9),                              # left arm
    (6, 8), (8, 10),                             # right arm
    # Legs
    (11, 13), (13, 15),                          # left leg
    (12, 14), (14, 16),                          # right leg
]

# Feet edges (6 joints: 17-22)
_FEET_EDGES = [
    (15, 17), (15, 18), (15, 19),               # left ankle → toes/heel
    (16, 20), (16, 21), (16, 22),               # right ankle → toes/heel
]

# Hand edges — 5 finger chains per hand (wrist → tip)
# Left hand: joints 91-111, where 91 = wrist
# Finger layout: [wrist, thumb(4), index(4), middle(4), ring(4), pinky(4)]
def _hand_edges(offset: int, wrist_body: int) -> list[tuple[int, int]]:
    """Generate edges for one hand. offset=91 for left, 112 for right."""
    edges = [(wrist_body, offset)]  # body wrist → hand wrist
    wrist = offset
    for finger_start in range(1, 21, 4):  # 5 fingers × 4 joints each
        edges.append((wrist, offset + finger_start))
        for j in range(finger_start, finger_start + 3):
            edges.append((offset + j, offset + j + 1))
    return edges

_LEFT_HAND_EDGES = _hand_edges(91, 9)    # left_wrist (body joint 9)
_RIGHT_HAND_EDGES = _hand_edges(112, 10) # right_wrist (body joint 10)

SKELETON_EDGES = _BODY_EDGES + _FEET_EDGES + _LEFT_HAND_EDGES + _RIGHT_HAND_EDGES
