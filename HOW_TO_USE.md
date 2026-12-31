# How to Use the Industrial Object Detection App

This guide walks you through using the app to detect equipment, vehicles and personnel in images and video.
No programming knowledge is needed once the app is installed.

---

## 1. Start the app

Open a terminal in the project folder and type:

```
uv run streamlit run app.py
```

Your web browser opens the app at **http://localhost:8501**. Keep the terminal window open while you use the app.
Closing it stops the app.

> **First time on this computer?** The app must be installed once while you have internet.
> See "Setup" in [README.md](README.md). After that, it works offline.

---

## 2. Choose the model (left sidebar)

| Option | When to use it |
|---|---|
| **Pretrained YOLO26n (COCO, 80 classes)** | Default. Detects people and vehicles (person, car, truck, bus, motorcycle, bicycle) and other everyday objects. |
| **Custom trained weights (.pt)** | Upload the `best.pt` file from your own training to detect your project's classes, such as industrial equipment. |

---

## 3. Adjust the settings (left sidebar)

| Setting | What it does | When to change it |
|---|---|---|
| **Classes to detect** | Only these classes are shown. Empty = all classes. | Pick e.g. *person*, *car* and *truck* to focus on personnel and vehicles. |
| **Confidence threshold** | Hides boxes the model is less sure about. Default 0.25. | **Lower** it to find more objects (more false alarms). **Raise** it if wrong boxes appear. |
| **Overlap (IoU) threshold** | Removes duplicate boxes on the same object. YOLO26 does not use it. | Only for models such as YOLOv8/YOLO11 that show double boxes. |
| **Image size (pixels)** | Size images are resized to before detection. Default 640. | Larger helps with small, distant objects but is slower. Best kept at the size the model was trained at. |

Results update automatically when you change a setting (for video and evaluation, click the button again).

---

## 4. Images tab

1. Click **Upload** (or drag files onto the upload box) and choose one or more images (PNG, JPG, BMP or WebP).
   No images yet? Choose a **sample set** under the upload box.
2. The **Detection summary** shows:

| Item | Meaning |
|---|---|
| **Images analysed** | How many images were processed |
| **Objects detected** | Total boxes across all images |
| **Classes found** | How many different classes were found |
| **Table** | One row per image, with the number of objects of each class |
| **Bar chart** | Objects per class across all images |

3. Click an image name under **Image details** to see the original next to the annotated image, and a table with
   one row per object:

| Column | Meaning |
|---|---|
| `id` | Object number |
| `class` | What the model thinks the object is |
| `confidence` | How sure the model is, 0-1 |
| `x1`, `y1`, `x2`, `y2` | Box corners in pixels (top-left and bottom-right) |
| `width_px`, `height_px` | Box size in pixels |

---

## 5. Video tab

1. Upload a video (MP4, AVI, MOV, MKV, M4V or WebM).
2. Choose **Analyse every Nth frame**: 1 analyses every frame (slowest); 5 analyses one frame in five.
3. Leave **Track objects across frames** on to count each object once, rather than once per frame.
4. Click **Analyse video** and wait for the progress bar.

You then see:

- **Frames analysed**, **Most objects in one frame**, and **Unique objects tracked**.
- The **annotated video**, playable in the page.
- A table per class: frames the class was seen in, most seen in one frame, and unique tracked objects.
- A **chart** of objects per class over time. A rising line means more of that object in view.

---

## 6. Dataset review tab

Use this before training to check the dataset.

1. Enter the path to your dataset's **data.yaml** (the sample `samples/coco8/data.yaml` is filled in).
2. Read the results:

| Section | What to look for |
|---|---|
| **Splits** | Images, labelled images, background images (no objects) and objects in train/val/test. |
| **Objects per class** | Classes with very few objects will be detected poorly. A warning lists classes with none. |
| **Annotation quality** | Label file errors: wrong number of values, unknown class number, coordinates outside 0-1, zero-size boxes, duplicates. Fix these before training. |
| **Labelled images** | The images with their labelled boxes drawn. Check that boxes are tight and classes are right. |

---

## 7. Evaluation tab

1. Enter the path to **data.yaml** and choose the **split** (normally *val*, or *test* if you have one).
2. Click **Run evaluation**.

| Metric | Meaning |
|---|---|
| **Precision** | Of the boxes the model drew, the share that are correct. |
| **Recall** | Of the labelled objects, the share the model found. |
| **mAP50** | Average precision when a box must overlap the label by at least 50%, averaged over classes. |
| **mAP50-95** | The same, averaged over stricter overlaps from 50% to 95%. The standard score. |

All values are 0-1; higher is better. The per-class table shows which classes are weak. The confusion matrix shows
which classes get mixed up. If the model's classes do not match the dataset's, a warning appears: use weights
trained on that dataset.

---

## 8. Save the results

- **Images:** summary (CSV), annotated image (PNG) and detections (CSV) per image.
- **Video:** annotated video (WebM) and per-frame counts (CSV).
- **Dataset review:** annotation problems (CSV).
- **Evaluation:** per-class metrics (CSV).

---

## 9. Troubleshooting

| Problem | Solution |
|---|---|
| The browser didn't open | Go to **http://localhost:8501** yourself. |
| "The model could not be loaded" | The default weights are missing. While online, run `uv run python scripts/download_model.py` once. For uploaded weights, check that it is a YOLO **detection** model (`.pt`). |
| Equipment is not detected | The pretrained model does not know industrial equipment. Upload weights trained on your classes. |
| Too many wrong boxes | Raise the **Confidence threshold**. |
| Objects are missed | Lower the **Confidence threshold**, or raise the **Image size** for small objects. |
| "No data.yaml found" | Check the path. It can be absolute, or relative to the app folder. |
| Video analysis is slow | Raise **Analyse every Nth frame**, or use a shorter clip. |
| To stop the app | Close the terminal window or press **Ctrl + C** in it. |
