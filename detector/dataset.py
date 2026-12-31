"""Review a YOLO-format dataset: images per split, objects per class, and annotation problems.

A YOLO dataset has a data.yaml (paths to the train/val/test images and the class names) and one .txt
label file per image, with one line per object: `class x_center y_center width height`, all 0-1.
Paths are resolved with Ultralytics' own loader, so the review sees the same files training would.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, img2label_paths
from ultralytics.utils.plotting import Annotator, colors

SPLITS = ("train", "val", "test")


@dataclass
class Dataset:
    yaml_path: Path
    names: dict[int, str]
    images: dict[str, list[Path]]  # split -> image paths


@dataclass
class Review:
    splits: pd.DataFrame  # one row per split
    classes: pd.DataFrame  # objects per class and split
    issues: pd.DataFrame  # one row per annotation problem
    labels: dict[Path, np.ndarray] = field(default_factory=dict)  # image -> (n, 5) array of valid labels


def _list_images(source: str) -> list[Path]:
    """A split can be a folder of images, a .txt file listing images, or a single image."""
    p = Path(source)
    if p.is_dir():
        return sorted(f for f in p.rglob("*") if f.suffix[1:].lower() in IMG_FORMATS)
    if p.suffix == ".txt" and p.exists():
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [Path(ln) if Path(ln).is_absolute() else (p.parent / ln).resolve() for ln in lines]
    return [p] if p.exists() else []


def load_dataset(yaml_path: str | Path) -> Dataset:
    data = check_det_dataset(str(yaml_path), autodownload=False)
    images = {}
    for split in SPLITS:
        src = data.get(split)
        if src:
            images[split] = [img for s in (src if isinstance(src, list) else [src]) for img in _list_images(s)]
    return Dataset(Path(yaml_path), dict(data["names"]), images)


def _check_label_file(path: Path, nc: int) -> tuple[np.ndarray, list[str]]:
    """Read a label file and return (valid labels, problems found). Same checks as Ultralytics training."""
    problems, rows = [], []
    lines = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for n, parts in enumerate(lines, 1):
        if len(parts) != 5:
            problems.append(f"line {n}: expected 5 values, found {len(parts)}")
            continue
        try:
            cls, *box = float(parts[0]), *map(float, parts[1:])
        except ValueError:
            problems.append(f"line {n}: values are not numbers")
            continue
        if cls != int(cls) or not 0 <= cls < nc:
            problems.append(f"line {n}: class {parts[0]} is not in data.yaml (0-{nc - 1})")
        elif any(v < 0 or v > 1 for v in box):
            problems.append(f"line {n}: coordinates outside 0-1 (not normalised?)")
        elif box[2] <= 0 or box[3] <= 0:
            problems.append(f"line {n}: box has zero width or height")
        else:
            rows.append([cls, *box])
    arr = np.array(rows, dtype=np.float32).reshape(-1, 5)
    unique = np.unique(arr, axis=0)
    if len(unique) < len(arr):
        problems.append(f"{len(arr) - len(unique)} duplicate box(es)")
    return unique if len(unique) < len(arr) else arr, problems


def review(ds: Dataset) -> Review:
    nc = len(ds.names)
    split_rows, issues, labels = [], [], {}
    counts = {split: np.zeros(nc, dtype=int) for split in ds.images}
    for split, imgs in ds.images.items():
        labelled = boxes = 0
        for img, lbl in zip(imgs, map(Path, img2label_paths([str(i) for i in imgs]))):
            if not img.exists():
                issues.append({"split": split, "image": img.name, "problem": "image file missing"})
                continue
            if not lbl.exists() or lbl.stat().st_size == 0:
                labels[img] = np.zeros((0, 5), np.float32)  # background image: no objects
                continue
            arr, problems = _check_label_file(lbl, nc)
            issues += [{"split": split, "image": img.name, "problem": p} for p in problems]
            labels[img] = arr
            labelled += bool(len(arr))
            boxes += len(arr)
            np.add.at(counts[split], arr[:, 0].astype(int), 1)
        split_rows.append({"split": split, "images": len(imgs), "labelled_images": labelled,
                           "background_images": len(imgs) - labelled, "objects": boxes})

    classes = pd.DataFrame({"class": [ds.names[i] for i in range(nc)]})
    for split, c in counts.items():
        classes[split] = c
    classes["total"] = classes[list(counts)].sum(axis=1)
    return Review(
        splits=pd.DataFrame(split_rows),
        classes=classes,
        issues=pd.DataFrame(issues, columns=["split", "image", "problem"]),
        labels=labels,
    )


def draw_labels(image_path: Path, labels: np.ndarray, names: dict[int, str]) -> np.ndarray:
    """Draw the labelled (ground-truth) boxes on an image, in the same colours YOLO uses. Returns RGB."""
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(image_path)).convert("RGB"))
    h, w = rgb.shape[:2]
    annotator = Annotator(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    for cls, xc, yc, bw, bh in labels:
        box = [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]
        annotator.box_label(box, names.get(int(cls), str(int(cls))), color=colors(int(cls), True))
    return cv2.cvtColor(annotator.result(), cv2.COLOR_BGR2RGB)
