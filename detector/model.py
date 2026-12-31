"""Load YOLO weights from a local file, so the app works offline after one download.

The default is the pretrained YOLO26n model (COCO, 80 classes). It already knows people and vehicles
(person, car, truck, bus, ...). Industrial equipment needs custom weights trained on a labelled dataset,
for example the `best.pt` that Ultralytics training writes to runs/detect/train/weights/.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_WEIGHTS = MODELS_DIR / "yolo26n.pt"
UPLOADS_DIR = MODELS_DIR / "uploaded"


def load_model(weights: str | Path) -> YOLO:
    """Load a YOLO detection model from a .pt file on disk."""
    weights = Path(weights)
    if not weights.exists():
        raise FileNotFoundError(
            f"{weights} not found. While online, run: uv run python scripts/download_model.py"
        )
    model = YOLO(str(weights))
    if model.task != "detect":
        raise ValueError(f"{weights.name} is a '{model.task}' model; this app needs an object detection model.")
    return model


def save_uploaded_weights(data: bytes, name: str) -> Path:
    """Store uploaded weights under models/uploaded/ (named by content hash, so re-uploads are reused)."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOADS_DIR / f"{Path(name).stem}_{hashlib.sha1(data).hexdigest()[:10]}.pt"
    if not path.exists():
        path.write_bytes(data)
    return path
