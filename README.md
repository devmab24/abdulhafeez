# YOLO-Based Industrial Object Detection System for Oil and Gas Operations

A web app that finds and locates objects such as equipment, vehicles and personnel in images or video from industrial
sites, using the YOLO (You Only Look Once) object detection architecture. It is built with Python, Streamlit and
Ultralytics YOLO, and runs on an ordinary laptop. The pretrained model weights are included, so after installing
the dependencies it works without internet.

For step-by-step instructions on using the app, see [HOW_TO_USE.md](HOW_TO_USE.md).

## Presentation

The final project presentation (12 slides, presented by Abdulhafeez Tanko Mai karfi) is in the parent repository:

- [PDF](https://github.com/devmab24/3Logy-NDI-AI-ML-Crash/blob/main/presentations/YOLO_Industrial_Object_Detection_Final_Presentation.pdf)
- [PowerPoint](https://github.com/devmab24/3Logy-NDI-AI-ML-Crash/blob/main/presentations/YOLO_Industrial_Object_Detection_Final_Presentation.pptx)

## What it does

| Tab | What it does |
|---|---|
| **Images** | Detects objects in one or many images. Draws a box with the class and confidence on each object, counts objects per class, and exports annotated images and CSV tables. |
| **Video** | Detects objects in video footage (every Nth frame). Optionally tracks objects so each one is counted once. Shows the annotated video, a chart of objects over time, and exports the video and per-frame counts. |
| **Dataset review** | Checks a YOLO-format dataset: images and objects per split, objects per class, background images, and errors in the label files. Shows images with their labelled boxes. |
| **Evaluation** | Measures the model on a labelled split: precision, recall, mAP50 and mAP50-95, overall and per class, with a confusion matrix and precision-recall curve. |

The sidebar selects the model (pretrained YOLO26n, or your own trained `.pt` weights), the classes to detect, and
the confidence, overlap (IoU) and image size settings.

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Model | Loads YOLO weights from a local `.pt` file. The default is YOLO26n pretrained on COCO (80 classes, including person, car, truck and bus). Custom weights trained on your own classes can be uploaded. | `detector/model.py` |
| 2. Detection | Each image (or video frame) is resized to the chosen image size and passed through YOLO once. Boxes below the confidence threshold are dropped. | `detector/detect.py` → `detect_image` |
| 3. Tracking (video) | ByteTrack (built into Ultralytics) links boxes between frames and gives each object an ID, so objects are counted once. | `process_video` |
| 4. Dataset review | Reads `data.yaml` with Ultralytics' own loader and checks every label file (5 values per line, class in range, coordinates 0-1, non-zero size, no duplicates), the same checks Ultralytics applies before training. | `detector/dataset.py` |
| 5. Evaluation | Runs Ultralytics validation on the chosen split and collects precision, recall, mAP50 and mAP50-95. | `detector/evaluate.py` |
| 6. Display | Tables, charts, annotated images and video. | `app.py` |

## Setup

Requirements: Windows, macOS or Linux, and [uv](https://docs.astral.sh/uv/getting-started/installation/).
uv installs the right Python version (3.12) by itself.

```bash
# 1. Install the dependencies (needs internet, once)
uv sync

# 2. Start the app
uv run streamlit run app.py
```

The app opens at **http://localhost:8501**. After step 1, no internet connection is needed: the pretrained YOLO26n
weights (`models/yolo26n.pt`, about 5 MB) are part of the repository. If the file is ever missing, run
`uv run python scripts/download_model.py` once while online.

PyTorch is installed as the CPU-only build on every platform (set in `pyproject.toml`). It is much smaller than
the default build and needs no GPU; YOLO26n runs fast enough on a CPU.

## Deploying on Streamlit Community Cloud

The repository deploys as it is: choose `app.py` as the main file. Streamlit Community Cloud installs the Python
dependencies from `uv.lock`, and the system libraries OpenCV needs (`libgl1`, `libglib2.0-0`) from
`packages.txt`. Without `packages.txt`, the app stops at `import cv2` with an `ImportError`.

## Using your own trained model

Train with Ultralytics on your YOLO-format dataset, for example:

```bash
uv run yolo detect train model=models/yolo26n.pt data=path/to/data.yaml epochs=100 imgsz=640
```

Then choose **Custom trained weights (.pt)** in the sidebar and upload `runs/detect/train/weights/best.pt`.
Use the **Evaluation** tab with the same `data.yaml` to report precision, recall and mAP.

## Project structure

```
app.py                    Streamlit user interface
detector/
  model.py                Load YOLO weights (default or uploaded)
  detect.py               Image and video detection, tracking, result tables
  dataset.py              YOLO dataset review and label checks, drawing labelled boxes
  evaluate.py             Precision, recall and mAP on a labelled split
scripts/
  download_model.py       Re-downloads the pretrained YOLO26n weights if models/yolo26n.pt is missing
samples/
  images/                 2 sample photos shipped with Ultralytics (bus.jpg, zidane.jpg)
  coco8/                  8 labelled COCO images (4 train, 4 val) with data.yaml, for the review and evaluation tabs
models/
  yolo26n.pt              Pretrained YOLO26n weights (COCO, 80 classes); uploaded weights go to models/uploaded/
pyproject.toml, uv.lock   Dependencies (managed by uv)
packages.txt              System libraries for Streamlit Community Cloud
```

## Sample data

The samples are general-purpose images, **not oil and gas footage**. They are there so every tab can be tried
offline:

- **`samples/images/`**: two photos shipped with the Ultralytics package (people and a bus).
- **`samples/coco8/`**: the first 8 images of COCO train2017 with their labels, packaged by Ultralytics
  (CC BY 4.0). Checked in the app with the pretrained YOLO26n on the 4 validation images: precision 0.551,
  recall 0.962, mAP50 0.948, mAP50-95 0.675. Four images is far too few for a real measurement; this only shows
  that the evaluation pipeline works.

## Limitations

- **Classes:** the pretrained model only knows the 80 COCO classes. It can detect personnel and vehicles, but not
  industrial equipment such as wellheads, valves or pipelines. Those need custom weights trained on labelled
  images of that equipment.
- **Video format:** the annotated video is saved as WebM, because it plays in every browser without extra
  codecs.
- **Speed:** on a laptop CPU, YOLO26n takes about 0.1 s per image at 640 px. Long videos take a while; raise
  "Analyse every Nth frame" to speed them up.
- **Tracking:** a new object gets an ID once it has been seen in a couple of analysed frames, so very short
  appearances may not be counted as tracked.
