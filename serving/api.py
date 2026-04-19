"""FastAPI service that serves the document classification model.

Exposes a single endpoint (``POST /predict``) that accepts an image upload and
returns the predicted document class index. The class-to-label mapping is kept
on the client side (see ``webapp/api.py``) so this service stays model-agnostic.
"""

import os
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, UploadFile
from PIL import Image, ImageOps

from ResNetClassifier import LitJQOVResNetClassifier

INPUT_SIZE = (500, 500)
DEFAULT_CHECKPOINT = "../artifacts/residual_best_model.ckpt"
CHECKPOINT_PATH = Path(os.getenv("MODEL_CHECKPOINT", DEFAULT_CHECKPOINT))

app = FastAPI(title="Document Classification API")
prediction_model = LitJQOVResNetClassifier.load_from_checkpoint(CHECKPOINT_PATH)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Decode an uploaded image and prepare it for model inference.

    Args:
        image_bytes: Raw bytes of the uploaded image (PNG, JPG, ...).

    Returns:
        A 2D numpy array of shape ``INPUT_SIZE`` with values in ``[0, 1]``,
        converted to grayscale and padded with white to preserve aspect ratio.
    """
    image = Image.open(BytesIO(image_bytes)).convert("L")
    padded = ImageOps.pad(image, INPUT_SIZE, color="white")
    return np.array(padded) / 255


def predict_with_model(image_bytes: bytes) -> int:
    """Run inference and return the predicted class index.

    Args:
        image_bytes: Raw bytes of the uploaded image.

    Returns:
        The integer class index (``0``-``15`` for RVL-CDIP).
    """
    model_input = torch.tensor(preprocess_image(image_bytes), dtype=torch.float).unsqueeze(0)
    return torch.argmax(prediction_model(model_input), dim=1).item()


@app.post("/predict")
async def predict(file: UploadFile):
    """Classify a single document image uploaded as multipart/form-data."""
    image_bytes = await file.read()
    prediction = predict_with_model(image_bytes)
    return {"filename": file.filename, "prediction": [str(prediction)]}
