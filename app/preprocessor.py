import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


class VideoPreprocessor:
    def __init__(
        self,
        num_frames: int = 30,
        frame_size: tuple[int, int] = (112, 112),
        sampling_strategy: str = "uniform",
    ):
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.sampling_strategy = sampling_strategy

    def extract_frames(self, video_path: str) -> np.ndarray:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                raise ValueError(f"Video has no frames: {video_path}")

            indices = self._compute_frame_indices(total_frames)
            frames = self._read_frames(cap, indices)
            frames = self._pad_frames(frames)
        finally:
            cap.release()

        return np.array(frames[: self.num_frames])

    def normalize_frames(self, frames: np.ndarray) -> np.ndarray:
        frames = frames.astype(np.float32) / 255.0
        return (frames - IMAGENET_MEAN) / IMAGENET_STD

    def _compute_frame_indices(self, total_frames: int) -> np.ndarray:
        if self.sampling_strategy == "uniform":
            return np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        start = max(0, (total_frames - self.num_frames) // 2)
        return np.arange(start, start + self.num_frames)

    def _read_frames(self, cap: cv2.VideoCapture, indices: np.ndarray) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, self.frame_size)
                frames.append(frame)
            elif frames:
                logger.warning("Failed to read frame %d, duplicating last frame", idx)
                frames.append(frames[-1].copy())
        return frames

    def _pad_frames(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        while len(frames) < self.num_frames:
            if frames:
                frames.append(frames[-1].copy())
            else:
                frames.append(
                    np.zeros((*self.frame_size, 3), dtype=np.uint8)
                )
        return frames
