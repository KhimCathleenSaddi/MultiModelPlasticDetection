from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps


APP_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = APP_DIR / "weights"
SAMPLES_DIR = APP_DIR / "images_sample"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}

st.set_page_config(
    page_title="Multi-Model River Plastic Detection",
    layout="wide",
)


def discover_weights() -> list[Path]:
    return sorted(
        path
        for path in WEIGHTS_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pt"
    )


def discover_sample_images() -> list[Path]:
    return sorted(
        path
        for path in SAMPLES_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


@st.cache_resource(show_spinner="Loading model weights...")
def load_model(model_path: str, modified_ns: int):
    from ultralytics import YOLO

    return YOLO(model_path)


def run_model(model, image: Image.Image, confidence: float, image_size: int):
    result = model.predict(
        source=image,
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )[0]
    if result.boxes is None:
        raise ValueError(
            "This weight did not return object detections. "
            "Use an Ultralytics detection or segmentation .pt weight."
        )

    annotated_rgb = result.plot()[:, :, ::-1].copy()
    detections = []
    for box, class_id, score in zip(
        result.boxes.xyxy.tolist(),
        result.boxes.cls.tolist(),
        result.boxes.conf.tolist(),
    ):
        detections.append(
            {
                "Class": result.names[int(class_id)],
                "Confidence": round(float(score), 4),
                "x_min": round(box[0], 1),
                "y_min": round(box[1], 1),
                "x_max": round(box[2], 1),
                "y_max": round(box[3], 1),
            }
        )

    return annotated_rgb, detections


st.title("Multi-Model River Plastic Detection")
st.caption(
    "Run one or more local Ultralytics detection or segmentation models "
    "against an uploaded image or a sample."
)

weights = discover_weights()
sample_images = discover_sample_images()

if not weights:
    st.info(
        f"No model weights found. Add one or more `.pt` files under "
        f"`{WEIGHTS_DIR.relative_to(APP_DIR)}` (subfolders are supported), "
        "then refresh the app."
    )

with st.sidebar:
    st.header("Inference")
    image_source = st.radio("Image source", ("Upload an image", "Sample image"))

    uploaded_image = None
    selected_sample = None
    if image_source == "Upload an image":
        uploaded_image = st.file_uploader(
            "Choose an image",
            type=sorted(extension.lstrip(".") for extension in IMAGE_EXTENSIONS),
        )
    elif sample_images:
        selected_sample = st.selectbox(
            "Choose a sample",
            sample_images,
            format_func=lambda path: path.relative_to(SAMPLES_DIR).as_posix(),
        )
    else:
        st.info("Add sample images to `app/images_sample` to use this option.")

    weight_labels = {
        path: path.relative_to(WEIGHTS_DIR).as_posix() for path in weights
    }
    selected_weights = st.multiselect(
        "Models",
        options=weights,
        format_func=lambda path: weight_labels[path],
        help="Select one model or several to compare their detections.",
    )
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )
    image_size = st.select_slider(
        "Inference image size",
        options=(320, 480, 640, 800, 1024),
        value=640,
    )

if uploaded_image is not None:
    input_image = ImageOps.exif_transpose(Image.open(uploaded_image)).convert("RGB")
    input_label = uploaded_image.name
elif selected_sample is not None:
    input_image = ImageOps.exif_transpose(Image.open(selected_sample)).convert("RGB")
    input_label = selected_sample.relative_to(SAMPLES_DIR).as_posix()
else:
    input_image = None
    input_label = ""

run_disabled = (
    not weights
    or not selected_weights
    or input_image is None
)
if st.button("Run inference", type="primary", disabled=run_disabled):
    model_outputs = []
    progress = st.progress(0, text="Starting inference...")
    for index, weight_path in enumerate(selected_weights):
        relative_name = weight_labels[weight_path]
        progress.progress(
            index / len(selected_weights),
            text=f"Running {relative_name}...",
        )
        model = load_model(str(weight_path), weight_path.stat().st_mtime_ns)
        annotated_image, detections = run_model(
            model,
            input_image,
            confidence,
            image_size,
        )
        model_outputs.append(
            {
                "name": relative_name,
                "image": annotated_image,
                "detections": detections,
            }
        )
    progress.progress(1.0, text="Inference complete.")
    st.session_state["inference_outputs"] = {
        "input_label": input_label,
        "outputs": model_outputs,
    }

previous_run = st.session_state.get("inference_outputs")
if previous_run:
    st.subheader(f"Results for {previous_run['input_label']}")
    output_columns = st.columns(2)
    all_detections = []
    for index, output in enumerate(previous_run["outputs"]):
        with output_columns[index % 2]:
            st.markdown(f"**{output['name']}**")
            st.image(output["image"], use_container_width=True)
            st.metric("Detections", len(output["detections"]))
            all_detections.extend(
                {"Model": output["name"], **detection}
                for detection in output["detections"]
            )

    if all_detections:
        st.subheader("Detection details")
        st.dataframe(all_detections, use_container_width=True, hide_index=True)
    else:
        st.info("The selected models did not detect any objects.")
elif input_image is not None:
    st.subheader("Input image")
    st.image(input_image, caption=input_label, use_container_width=True)
