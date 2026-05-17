# 🚢 ai-bi-app

End-to-end AI + Business Intelligence demo on the Titanic dataset.
Trains three classifiers, tracks them with **MLflow + DagsHub**, registers the
best as `champion`, serves predictions through a **Streamlit** UI, and lets you
ask **Gemini** questions about the data.

## Features

- **ML training pipeline** (`ml/train.py`): RandomForest, LogisticRegression, XGBoost — tracked & registered in MLflow
- **Champion model** automatically promoted in the MLflow registry (by F1)
- **Streamlit app** with 5 tabs:
  1. Project info
  2. Single passenger prediction
  3. Batch CSV upload
  4. Gemini AI analysis
  5. Dashboard + activity log
- **Action logger** — every user action is appended to `logs/predictions.csv`

## Project layout

```
ai-bi-app/
├── app/
│   ├── main.py          # Streamlit UI (5 tabs)
│   └── logger.py        # CSV action logger
├── ml/
│   └── train.py         # Train + MLflow + DagsHub + champion alias
├── data/
│   └── titanic.csv
├── logs/
│   └── predictions.csv  # generated at runtime
├── .env                 # local secrets (not committed)
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

## Configuration

The app reads secrets from `.env` first, then falls back to `st.secrets`.

### Option A — `.env` (local dev)

```env
DAGSHUB_TOKEN=your_dagshub_token
DAGSHUB_USER=your_dagshub_username
DAGSHUB_REPO=your_dagshub_repo
GEMINI_API_KEY=your_gemini_api_key
```

### Option B — Streamlit Cloud / shared deploys

Create `.streamlit/secrets.toml` (do **not** commit):

```toml
DAGSHUB_TOKEN = "your_dagshub_token"
DAGSHUB_USER = "your_dagshub_username"
DAGSHUB_REPO = "your_dagshub_repo"
GEMINI_API_KEY = "your_gemini_api_key"
```

## Usage

```bash
# 1. Train models & register champion
python ml/train.py

# 2. Launch the app
streamlit run app/main.py
```

Without DagsHub credentials, training falls back to a local `mlruns/` folder.
Without a Gemini key, the AI tab is disabled but the rest of the app works.

## Tech stack

Streamlit · scikit-learn · XGBoost · MLflow · DagsHub · Plotly · Google Generative AI
