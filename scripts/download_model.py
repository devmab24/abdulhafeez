"""Download the pretrained YOLO26n weights once (while online) so the app can run offline later.

Run: uv run python scripts/download_model.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector.model import DEFAULT_WEIGHTS  # noqa: E402

if __name__ == "__main__":
    from ultralytics import YOLO

    DEFAULT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(DEFAULT_WEIGHTS.parent)  # Ultralytics downloads into the current folder
    YOLO(DEFAULT_WEIGHTS.name)
    print(f"{DEFAULT_WEIGHTS} is saved locally; the app can now use it offline.")
