import logging
import os
import tempfile

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from .config import ALLOWED_VIDEO_TYPES
from .services import run_prediction

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/")
async def health_check():
    return {"status": "ok"}


@router.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    content_type = file.content_type or ""
    if not content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a video")

    suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        contents = await file.read()
        tmp.write(contents)
        tmp.close()

        result = run_prediction(
            tmp.name,
            request.app.state.model,
            request.app.state.preprocessor,
            request.app.state.device,
        )
        return result
    except ValueError as exc:
        logger.error("Prediction failed: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        os.unlink(tmp.name)
