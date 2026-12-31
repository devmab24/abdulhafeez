"""Run YOLO detection on images and video, and turn the results into tables.

YOLO looks at the whole image once and returns a box, a class and a confidence score (0-1) for every
object it finds. This module draws those boxes and lists them per image or per video frame.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO

DETECTION_COLUMNS = ["id", "class", "confidence", "x1", "y1", "x2", "y2", "width_px", "height_px"]


@dataclass
class Settings:
    conf: float = 0.25  # minimum confidence for a box to be kept
    iou: float = 0.5  # NMS overlap threshold (ignored by NMS-free models such as YOLO26)
    imgsz: int = 640  # size the image is resized to before detection
    classes: list[int] | None = None  # class ids to keep; None = all

    def kwargs(self) -> dict:
        return {"conf": self.conf, "iou": self.iou, "imgsz": self.imgsz, "classes": self.classes, "verbose": False}


def load_image(data: bytes) -> np.ndarray:
    """Read image bytes into an RGB array, applying the EXIF rotation (as Ultralytics does for training)."""
    return np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))


def boxes_table(result) -> pd.DataFrame:
    """One row per detected object."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return pd.DataFrame(columns=DETECTION_COLUMNS)
    xyxy = boxes.xyxy.cpu().numpy()
    rows = []
    for i, (box, conf, cls) in enumerate(zip(xyxy, boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(int)), 1):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        rows.append({
            "id": i, "class": result.names[cls], "confidence": round(float(conf), 3),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2, "width_px": x2 - x1, "height_px": y2 - y1,
        })
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def detect_image(model: YOLO, rgb: np.ndarray, settings: Settings) -> tuple[pd.DataFrame, np.ndarray]:
    """Detect objects in one RGB image. Returns (detections table, annotated RGB image)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # Ultralytics expects BGR arrays
    result = model.predict(bgr, **settings.kwargs())[0]
    return boxes_table(result), cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)


@dataclass
class VideoResult:
    frames: pd.DataFrame  # one row per analysed frame: frame, time_s, total, then one column per class
    classes: pd.DataFrame  # one row per class: most seen in one frame, unique tracked objects
    video_path: Path  # annotated video (WebM, plays in the browser)
    fps: float
    analysed: int
    total_frames: int


def process_video(
    weights: str | Path,
    video_path: str | Path,
    out_path: str | Path,
    settings: Settings,
    frame_step: int = 1,
    track: bool = True,
    on_progress: Callable[[float], None] | None = None,
) -> VideoResult:
    """Detect (and optionally track) objects in every `frame_step`-th frame of a video.

    Tracking gives each object an ID that stays the same from frame to frame, so objects can be counted
    once instead of once per frame. A fresh model is loaded so tracker state never leaks between videos.
    """
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("the video could not be opened")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    writer = None
    rows, track_ids = [], {}  # class name -> set of track ids
    index = analysed = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % frame_step == 0:
                if track:
                    result = model.track(frame, persist=analysed > 0, **settings.kwargs())[0]
                else:
                    result = model.predict(frame, **settings.kwargs())[0]
                annotated = result.plot()
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"VP80"),
                                             max(fps / frame_step, 1.0), (w, h))
                writer.write(annotated)

                names = [result.names[c] for c in result.boxes.cls.int().tolist()]
                row = {"frame": index, "time_s": round(index / fps, 2), "total": len(names)}
                for n in names:
                    row[n] = row.get(n, 0) + 1
                rows.append(row)
                if track and result.boxes.id is not None:
                    for n, tid in zip(names, result.boxes.id.int().tolist()):
                        track_ids.setdefault(n, set()).add(tid)
                analysed += 1
                if on_progress and total:
                    on_progress(min(index / total, 1.0))
            index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if analysed == 0:
        raise ValueError("no frames could be read from the video")

    frames = pd.DataFrame(rows).fillna(0)
    class_cols = sorted(c for c in frames.columns if c not in ("frame", "time_s", "total"))
    frames[class_cols] = frames[class_cols].astype(int)
    frames = frames[["frame", "time_s", "total", *class_cols]]
    classes = pd.DataFrame({
        "class": class_cols,
        "frames_seen": [int((frames[c] > 0).sum()) for c in class_cols],
        "max_in_one_frame": [int(frames[c].max()) for c in class_cols],
        "unique_tracked": [len(track_ids.get(c, ())) if track else None for c in class_cols],
    })
    return VideoResult(frames, classes, Path(out_path), fps, analysed, total or index)
