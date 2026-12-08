# Streamlit app

This app is self-contained and does not load or depend on the notebook in
`notebooks/`.

## Add models and sample images

Place Ultralytics detection or segmentation `.pt` weights in `weights/`.
Subfolders are supported and shown in the model picker. The app does not bundle
weights; add your trained weights before running inference.

Put optional sample images (`.bmp`, `.jpeg`, `.jpg`, `.png`, or `.webp`) in
`images_sample/`. Users can alternatively upload an image. Select one or more
weights and the app displays each model's results separately, along with
detection confidence and bounding-box details. It does not merge detections
into an ensemble or consensus.

## Run locally

From the repository root:

```bash
cd app
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Deploy to Streamlit Community Cloud

Connect the repository, set the app's root directory to `app`, and select
`app.py` as the entry point. The `requirements.txt` in this directory contains
the app's Python dependencies. The repository-root `packages.txt` contains
system libraries needed by standard `opencv-python`. In the app's Advanced
settings, select Python 3.12 to use a runtime supported by the app's native
dependencies. Add weights and sample images to their matching folders within
`app/`.
