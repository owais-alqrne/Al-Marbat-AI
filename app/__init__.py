import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI

from .config import (
    ATTENTION_HEADS,
    CHECKPOINT_PATH,
    DISEASE_CLASSES,
    DROPOUT_RATE,
    FRAME_SIZE,
    LSTM_HIDDEN_SIZE,
    LSTM_NUM_LAYERS,
    NUM_FRAMES,
    SYMPTOMS,
    get_device,
)
from .model import HorseAIDiseaseDetector
from .preprocessor import VideoPreprocessor
from .routes import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_device()

    model = HorseAIDiseaseDetector(
        num_classes=len(DISEASE_CLASSES),
        num_symptoms=len(SYMPTOMS),
        lstm_hidden_size=LSTM_HIDDEN_SIZE,
        lstm_num_layers=LSTM_NUM_LAYERS,
        attention_heads=ATTENTION_HEADS,
        dropout_rate=DROPOUT_RATE,
    )

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    logger.info("Model loaded from %s", CHECKPOINT_PATH)

    app.state.model = model
    app.state.device = device
    app.state.preprocessor = VideoPreprocessor(num_frames=NUM_FRAMES, frame_size=FRAME_SIZE)

    yield

    del app.state.model
    logger.info("Model unloaded")


def create_app() -> FastAPI:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    app = FastAPI(title="HorseAI Disease Detection API", lifespan=lifespan)
    app.include_router(router)
    return app
