import numpy as np
import torch

from .config import DISEASE_CLASSES, SYMPTOMS, SYMPTOM_THRESHOLD, get_severity_level
from .model import HorseAIDiseaseDetector
from .preprocessor import VideoPreprocessor


def run_prediction(
    video_path: str,
    model: HorseAIDiseaseDetector,
    preprocessor: VideoPreprocessor,
    device: torch.device,
) -> dict:
    video_tensor = _preprocess_video(video_path, preprocessor, device)

    with torch.no_grad():
        predictions = model(video_tensor)

    return {
        "disease": _parse_disease(predictions["disease"]),
        "severity": _parse_severity(predictions["severity"]),
        "symptoms": _parse_symptoms(predictions["symptoms"]),
    }


def _preprocess_video(
    video_path: str,
    preprocessor: VideoPreprocessor,
    device: torch.device,
) -> torch.Tensor:
    frames = preprocessor.extract_frames(video_path)
    frames = preprocessor.normalize_frames(frames)
    tensor = torch.FloatTensor(frames).permute(3, 0, 1, 2)  # [C, T, H, W]
    return tensor.unsqueeze(0).to(device)


def _parse_disease(logits: torch.Tensor) -> dict:
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    return {
        "predicted_class": DISEASE_CLASSES[pred_idx],
        "confidence": float(probs[pred_idx] * 100),
        "probabilities": {
            name: float(probs[i] * 100) for i, name in enumerate(DISEASE_CLASSES)
        },
    }


def _parse_severity(raw: torch.Tensor) -> dict:
    score = float(raw.cpu().item() * 10.0)
    return {
        "score": score,
        "level": get_severity_level(score),
    }


def _parse_symptoms(raw: torch.Tensor) -> dict:
    probs = raw.cpu().numpy()[0]
    detected = []
    details = {}

    for i, name in enumerate(SYMPTOMS):
        prob = float(probs[i])
        is_detected = prob > SYMPTOM_THRESHOLD
        details[name] = {"probability": prob, "detected": is_detected}
        if is_detected:
            detected.append(name)

    return {"detected": detected, "details": details}
