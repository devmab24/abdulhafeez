"""Streamlit UI: YOLO-based industrial object detection for oil and gas operations."""

import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from detector import dataset, detect, evaluate
from detector.model import DEFAULT_WEIGHTS, load_model, save_uploaded_weights

SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLE_DATASET = SAMPLES_DIR / "coco8" / "data.yaml"
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "m4v", "webm"]
PAGE_SIZE = 9

st.set_page_config(page_title="Industrial Object Detection", page_icon="🏭", layout="wide")


@st.cache_resource(show_spinner="Loading YOLO model...")
def get_model(weights: str):
    return load_model(weights)


@st.cache_data(show_spinner=False)
def analyse(data: bytes, weights: str, conf: float, iou: float, imgsz: int, classes: tuple[int, ...] | None):
    rgb = detect.load_image(data)
    table, annotated = detect.detect_image(get_model(weights), rgb, detect.Settings(conf, iou, imgsz, classes))
    return rgb, table, annotated


@st.cache_data(show_spinner="Reading dataset...")
def get_review(yaml_path: str, modified: float):  # `modified` makes the cache refresh when data.yaml changes
    ds = dataset.load_dataset(yaml_path)
    return ds, dataset.review(ds)


def png_bytes(rgb) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def resolve_yaml(text: str) -> Path | None:
    p = Path(text.strip().strip('"'))
    if not p.is_absolute():
        p = Path(__file__).parent / p
    if p.suffix.lower() not in (".yaml", ".yml") or not p.exists():
        st.warning(f"No data.yaml found at `{p}`.")
        return None
    return p


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Model")
    source = st.radio("Weights", ["Pretrained YOLO26n (COCO, 80 classes)", "Custom trained weights (.pt)"],
                      help="The pretrained model knows people and vehicles. Industrial equipment needs weights "
                           "trained on your own labelled dataset (e.g. runs/detect/train/weights/best.pt).")
    weights = DEFAULT_WEIGHTS
    if source.startswith("Custom"):
        uploaded = st.file_uploader("Upload trained weights", type=["pt"])
        if uploaded:
            weights = save_uploaded_weights(uploaded.getvalue(), uploaded.name)
        else:
            st.info("Upload a .pt file. Using the pretrained model until then.")
    try:
        model = get_model(str(weights))
    except Exception as e:
        st.error(f"The model could not be loaded ({e}).")
        st.stop()
    st.caption(f"`{Path(weights).name}` · {len(model.names)} classes")

    st.header("Settings")
    names = dict(model.names)
    picked = st.multiselect("Classes to detect", list(names.values()), placeholder="All classes",
                            help="Leave empty to detect every class the model knows.")
    classes = tuple(i for i, n in names.items() if n in picked) or None
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                     help="Boxes with a lower confidence are hidden. Lower finds more, with more false alarms.")
    iou = st.slider("Overlap (IoU) threshold", 0.1, 0.9, 0.5, 0.05,
                    help="How much two boxes may overlap before the weaker one is removed as a duplicate (NMS). "
                         "NMS-free models such as YOLO26 ignore this.")
    imgsz = st.select_slider("Image size (pixels)", [320, 480, 640, 960, 1280], 640,
                             help="Images are resized to this before detection. Larger finds small objects "
                                  "better but is slower. Use the size the model was trained at (usually 640).")
    settings = detect.Settings(conf, iou, imgsz, list(classes) if classes else None)

# ---------------- Main ----------------
st.title("🏭 Industrial Object Detection (YOLO)")
st.write("Detect and locate objects such as **equipment, vehicles and personnel** in images or video from "
         "industrial sites. YOLO (You Only Look Once) finds every object in one pass and draws a box around it "
         "with its class and a confidence score, to support visual monitoring and situational awareness.")

tab_img, tab_vid, tab_data, tab_eval = st.tabs(["🖼️ Images", "🎥 Video", "🗂️ Dataset review", "📊 Evaluation"])

# ---------------- Images ----------------
with tab_img:
    uploads = st.file_uploader("Images (PNG, JPG, BMP, WebP). Upload one or many.",
                               type=["png", "jpg", "jpeg", "bmp", "webp"], accept_multiple_files=True)
    images: list[tuple[str, bytes]] = [(f.name, f.getvalue()) for f in uploads or []]
    if not images:
        sample_sets = {"Ultralytics sample photos": SAMPLES_DIR / "images",
                       "COCO8 validation images": SAMPLES_DIR / "coco8" / "images" / "val"}
        choice = st.radio("No images yet? Try a sample set:", ["None", *sample_sets], horizontal=True)
        if choice != "None":
            images = [(p.name, p.read_bytes()) for p in sorted(sample_sets[choice].glob("*.jpg"))]

    if not images:
        st.info("Upload one or more images to start.")
    else:
        results = {}
        progress = st.progress(0.0, text="Detecting...")
        for i, (name, data) in enumerate(images):
            try:
                results[name] = analyse(data, str(weights), conf, iou, imgsz, classes)
            except Exception as e:  # keep going if one file is unreadable
                st.error(f"**{name}**: could not be analysed ({e}).")
            progress.progress((i + 1) / len(images), text=f"Analysed {i + 1}/{len(images)}")
        progress.empty()

        if results:
            all_dets = pd.concat([t.assign(image=n) for n, (_, t, _) in results.items()], ignore_index=True)
            summary = pd.DataFrame({"image": list(results), "objects": [len(t) for _, t, _ in results.values()]})
            if not all_dets.empty:
                per_class = pd.crosstab(all_dets["image"], all_dets["class"])
                summary = summary.join(per_class, on="image").fillna(0)
                summary[per_class.columns] = summary[per_class.columns].astype(int)

            st.subheader("Detection summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Images analysed", len(results))
            c2.metric("Objects detected", len(all_dets))
            c3.metric("Classes found", all_dets["class"].nunique() if not all_dets.empty else 0)
            st.dataframe(summary, hide_index=True, width="stretch")
            if not all_dets.empty:
                st.caption("Objects detected per class (all images)")
                st.bar_chart(all_dets["class"].value_counts(), sort=False)
            st.download_button("Download summary (CSV)", summary.to_csv(index=False), "detection_summary.csv",
                               "text/csv")

            st.subheader("Image details")
            for name, (rgb, table, annotated) in results.items():
                with st.expander(f"{name} — {len(table)} object(s)", expanded=len(results) == 1):
                    c1, c2 = st.columns(2)
                    c1.image(rgb, caption="Original", width="stretch")
                    c2.image(annotated, caption="Detected objects", width="stretch")
                    if table.empty:
                        st.info("No objects above the confidence threshold.")
                    else:
                        st.dataframe(table, hide_index=True, width="stretch")
                        d1, d2 = st.columns(2)
                        d1.download_button("Download annotated image (PNG)", png_bytes(annotated),
                                           f"{Path(name).stem}_detections.png", "image/png", key=f"png_{name}")
                        d2.download_button("Download detections (CSV)", table.to_csv(index=False),
                                           f"{Path(name).stem}_detections.csv", "text/csv", key=f"csv_{name}")

# ---------------- Video ----------------
with tab_vid:
    video = st.file_uploader("Video footage (" + ", ".join(t.upper() for t in VIDEO_TYPES) + ")", type=VIDEO_TYPES)
    c1, c2 = st.columns(2)
    frame_step = c1.slider("Analyse every Nth frame", 1, 30, 5,
                           help="1 = every frame (slowest). Higher values are faster on a laptop CPU.")
    track = c2.toggle("Track objects across frames", value=True,
                      help="Gives each object an ID that stays the same between frames, so it is counted once. "
                           "A new object is counted after it has been seen in a couple of analysed frames.")
    if video is None:
        st.info("Upload a video to start.")
    else:
        key = (video.file_id, str(weights), conf, iou, imgsz, classes, frame_step, track)
        if st.button("Analyse video", type="primary"):
            bar = st.progress(0.0, text="Analysing video...")
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / f"input{Path(video.name).suffix}"
                src.write_bytes(video.getvalue())
                try:
                    res = detect.process_video(weights, src, Path(tmp) / "annotated.webm", settings,
                                               frame_step, track,
                                               lambda p: bar.progress(p, text=f"Analysing video... {p:.0%}"))
                    st.session_state["video_result"] = (key, res, res.video_path.read_bytes())
                except Exception as e:
                    st.error(f"**{video.name}**: could not be analysed ({e}).")
            bar.empty()
        done = st.session_state.get("video_result")
        if done is not None and done[0] != key:
            st.info("Settings or video changed. Click **Analyse video** to update the results.")
        elif done is not None:
            _, res, webm = done
            c1, c2, c3 = st.columns(3)
            c1.metric("Frames analysed", res.analysed, f"of {res.total_frames}", delta_color="off")
            c2.metric("Most objects in one frame", int(res.frames["total"].max()))
            if track:
                c3.metric("Unique objects tracked", int(res.classes["unique_tracked"].sum()))
            else:
                c3.metric("Video length", f"{res.total_frames / res.fps:.1f} s")
            st.video(webm, format="video/webm")
            if not res.classes.empty:
                st.dataframe(res.classes, hide_index=True, width="stretch",
                             column_config={"frames_seen": "frames seen", "max_in_one_frame": "most in one frame",
                                            "unique_tracked": "unique objects (tracked)"})
                st.caption("Objects detected per analysed frame, over time (seconds)")
                st.line_chart(res.frames.set_index("time_s").drop(columns=["frame", "total"]))
            else:
                st.info("No objects above the confidence threshold in this video.")
            d1, d2 = st.columns(2)
            d1.download_button("Download annotated video (WebM)", webm, f"{Path(video.name).stem}_detections.webm",
                               "video/webm")
            d2.download_button("Download per-frame counts (CSV)", res.frames.to_csv(index=False),
                               f"{Path(video.name).stem}_frames.csv", "text/csv")

# ---------------- Dataset review ----------------
with tab_data:
    st.write("Check a YOLO-format dataset before training: how many images and objects each split has, "
             "whether the classes are balanced, and whether any label files have errors.")
    yaml_text = st.text_input("Path to data.yaml", str(SAMPLE_DATASET.relative_to(Path(__file__).parent)),
                              key="data_yaml", help="Absolute, or relative to the app folder.")
    yaml_path = resolve_yaml(yaml_text)
    if yaml_path:
        try:
            ds, rev = get_review(str(yaml_path), yaml_path.stat().st_mtime)
        except Exception as e:
            st.error(f"The dataset could not be read ({e}).")
            ds = rev = None
        if rev is not None:
            totals = rev.splits.sum(numeric_only=True)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Classes", len(ds.names))
            c2.metric("Images", int(totals.get("images", 0)))
            c3.metric("Labelled objects", int(totals.get("objects", 0)))
            c4.metric("Annotation problems", len(rev.issues))

            st.subheader("Splits")
            st.dataframe(rev.splits, hide_index=True, width="stretch",
                         column_config={"labelled_images": "labelled images",
                                        "background_images": "background images (no objects)"})
            st.subheader("Objects per class")
            st.dataframe(rev.classes, hide_index=True, width="stretch")
            present = rev.classes[rev.classes["total"] > 0]
            if not present.empty:
                st.caption("Labelled objects per class (classes with at least one object)")
                st.bar_chart(present.set_index("class")[list(ds.images)], stack=True, sort=False)
            empty = rev.classes.loc[rev.classes["total"] == 0, "class"].tolist()
            if empty:
                st.warning(f"{len(empty)} class(es) have no labelled objects: {', '.join(empty[:20])}"
                           f"{' ...' if len(empty) > 20 else ''}")

            st.subheader("Annotation quality")
            if rev.issues.empty:
                st.success("No problems found in the label files.")
            else:
                st.dataframe(rev.issues, hide_index=True, width="stretch")
                st.download_button("Download problems (CSV)", rev.issues.to_csv(index=False),
                                   "annotation_problems.csv", "text/csv")

            st.subheader("Labelled images")
            c1, c2 = st.columns(2)
            split = c1.selectbox("Split", list(ds.images))
            imgs = [p for p in ds.images.get(split, []) if p in rev.labels]
            pages = max(1, -(-len(imgs) // PAGE_SIZE))
            page = c2.number_input(f"Page (of {pages})", 1, pages, 1)
            cols = st.columns(3)
            for i, img in enumerate(imgs[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]):
                cols[i % 3].image(dataset.draw_labels(img, rev.labels[img], ds.names),
                                  caption=f"{img.name} · {len(rev.labels[img])} object(s)", width="stretch")

# ---------------- Evaluation ----------------
with tab_eval:
    st.write("Measure how well the selected model detects the labelled objects in a dataset split.")
    with st.expander("What do these numbers mean?"):
        st.markdown(
            "| Metric | Meaning |\n|---|---|\n"
            "| **Precision** | Of the boxes the model drew, the share that are correct. |\n"
            "| **Recall** | Of the labelled objects, the share the model found. |\n"
            "| **mAP50** | Mean average precision, counting a box as correct if it overlaps the label by at least "
            "50% (IoU 0.5). Averaged over classes. |\n"
            "| **mAP50-95** | The same, averaged over stricter overlaps from 50% to 95%. The standard COCO score. |\n\n"
            "All values are 0-1; higher is better. Evaluation uses its own very low confidence threshold, as is "
            "standard for mAP, so the sidebar confidence setting does not apply here."
        )
    c1, c2 = st.columns([3, 1])
    eval_text = c1.text_input("Path to data.yaml", str(SAMPLE_DATASET.relative_to(Path(__file__).parent)),
                              key="eval_yaml", help="Absolute, or relative to the app folder.")
    eval_split = c2.selectbox("Split", ["val", "test", "train"])
    eval_yaml = resolve_yaml(eval_text)
    if eval_yaml:
        try:
            ds_names = dataset.load_dataset(eval_yaml).names
            if ds_names != names:
                st.warning("The model's classes do not match this dataset's classes, so the scores will be "
                           "misleading. Use weights trained on this dataset.")
        except Exception as e:
            st.error(f"The dataset could not be read ({e}).")
            eval_yaml = None
    if eval_yaml:
        key = (str(weights), str(eval_yaml), eval_yaml.stat().st_mtime, eval_split, imgsz)
        if st.button("Run evaluation", type="primary"):
            with st.spinner("Evaluating..."):
                try:
                    st.session_state["eval_result"] = (key, evaluate.evaluate(weights, eval_yaml, eval_split, imgsz))
                except Exception as e:
                    st.error(f"Evaluation failed ({e}).")
        done = st.session_state.get("eval_result")
        if done is not None and done[0] != key:
            st.info("Model, dataset or settings changed. Click **Run evaluation** to update the results.")
        elif done is not None:
            ev = done[1]
            cols = st.columns(4)
            for col, (label, value) in zip(cols, ev.overall.items()):
                col.metric(label, f"{value:.3f}")
            st.subheader("Per class")
            st.dataframe(ev.per_class, hide_index=True, width="stretch")
            if not ev.per_class.empty:
                st.bar_chart(ev.per_class.set_index("Class")[["mAP50", "mAP50-95"]], stack=False)
            st.download_button("Download per-class metrics (CSV)", ev.per_class.to_csv(index=False),
                               "evaluation_per_class.csv", "text/csv")
            if ev.plots:
                plot_cols = st.columns(len(ev.plots))
                for col, (title, svg) in zip(plot_cols, ev.plots.items()):
                    col.image(svg, caption=title, width="stretch")
            st.caption("Speed per image: " + " · ".join(f"{k} {v:.1f} ms" for k, v in ev.speed_ms.items()
                                                         if k != "loss"))

st.caption("Detections support visual monitoring; they do not replace it. Check important results by eye, "
           "especially for objects or conditions the model was not trained on.")
