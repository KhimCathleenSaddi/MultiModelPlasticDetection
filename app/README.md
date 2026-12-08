# Streamlit app

This app is self-contained and does not load or depend on the notebook in
`notebooks/`.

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
the app's Python dependencies.
