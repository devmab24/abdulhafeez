"""Measure detection quality on a labelled dataset split: precision, recall and mAP.

- Precision: of the boxes the model drew, the share that are correct.
- Recall: of the labelled objects, the share the model found.
- mAP50: average precision over all recall levels, counting a box as correct when it overlaps the
  label by at least 50% (IoU 0.5), averaged over classes.
- mAP50-95: the same, averaged over stricter overlaps from 50% to 95%. The main COCO score.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

PLOTS = {"Confusion matrix": "confusion_matrix_normalized.svg", "Precision-recall curve": "BoxPR_curve.svg"}


@dataclass
class Evaluation:
    overall: dict[str, float]
    per_class: pd.DataFrame
    plots: dict[str, str]  # title -> SVG text
    speed_ms: dict[str, float]  # per image: preprocess, inference, postprocess


def evaluate(weights: str | Path, data_yaml: str | Path, split: str = "val", imgsz: int = 640) -> Evaluation:
    model = YOLO(str(weights))
    with tempfile.TemporaryDirectory() as tmp:
        metrics = model.val(data=str(data_yaml), split=split, imgsz=imgsz, plots=True, project=tmp,
                            name="val", exist_ok=True, verbose=False)
        save_dir = Path(metrics.save_dir)
        plots = {title: (save_dir / f).read_text(encoding="utf-8") for title, f in PLOTS.items() if (save_dir / f).exists()}
    box = metrics.box
    overall = {"precision": float(box.mp), "recall": float(box.mr), "mAP50": float(box.map50),
               "mAP50-95": float(box.map)}
    per_class = pd.DataFrame(metrics.summary(decimals=3))
    per_class = per_class.rename(columns={"Box-P": "precision", "Box-R": "recall", "Box-F1": "F1"})
    keep = ["Class", "Images", "Instances", "precision", "recall", "F1", "mAP50", "mAP50-95"]
    return Evaluation(overall, per_class[[c for c in keep if c in per_class.columns]], plots, dict(metrics.speed))
