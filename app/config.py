import os
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = BASE_DIR / "horseai_complete.pth"

# Model
NUM_FRAMES = 80
FRAME_SIZE = (224, 224)
LSTM_HIDDEN_SIZE = 512
LSTM_NUM_LAYERS = 2
ATTENTION_HEADS = 8
DROPOUT_RATE = 0.5
SYMPTOM_THRESHOLD = 0.5

# Disease classes
DISEASE_CLASSES = [
    "normal",
    "foaling",
]

# Symptom labels
SYMPTOMS = [
    "kicking_abdomen",
    "lying_down",
    "sweating",
    "difficulty_breathing",
    "abnormal_gait",
    "head_pressing",
    "loss_appetite",
    "restlessness",
    "tail_lifting",
    "milk_production",
    "vulva_swelling",
    "pacing_circling",
    "looking_at_flanks",
    "pawing_ground",
    "nesting_behavior",
    "contractions_visible",
]

# Allowed upload content types
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/avi", "video/mov", "video/quicktime", "video/x-msvideo"}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info("Using device: %s", device)
    return device


def get_severity_level(score: float) -> str:
    if score < 2.5:
        return "Very Mild"
    elif score < 5.0:
        return "Mild"
    elif score < 7.5:
        return "Moderate"
    return "Severe"
