"""Streamlit BI app: Titanic survival predictions + Gemini AI analysis."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv

import mlflow
import dagshub

from logger import log_action, read_log, count_actions, LOG_FILE

# -------------------------------------------------------------------- paths --
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "titanic.csv"

# --------------------------------------------------------------------- env ---
load_dotenv(ROOT / ".env")


def get_secret(key: str) -> str | None:
    """Read a secret from environment first, then fall back to st.secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return None


DAGSHUB_TOKEN = get_secret("DAGSHUB_TOKEN")
DAGSHUB_USER = get_secret("DAGSHUB_USER")
DAGSHUB_REPO = get_secret("DAGSHUB_REPO")
GEMINI_API_KEY = get_secret("GEMINI_API_KEY")

REGISTERED_MODEL_NAME = "titanic-classifier"
CHAMPION_ALIAS = "champion"

st.set_page_config(page_title="AI-BI Titanic App", page_icon="🚢", layout="wide")


# -------------------------------------------------------------- mlflow init --
def _use_local_mlruns() -> str:
    mlflow.set_tracking_uri(f"file:{(ROOT / 'mlruns').as_posix()}")
    return "Local mlruns/"


@st.cache_resource(show_spinner=False)
def setup_mlflow() -> str:
    if not (DAGSHUB_USER and DAGSHUB_REPO and DAGSHUB_TOKEN):
        return _use_local_mlruns()
    try:
        os.environ["DAGSHUB_USER_TOKEN"] = DAGSHUB_TOKEN
        os.environ["MLFLOW_TRACKING_USERNAME"] = DAGSHUB_USER
        os.environ["MLFLOW_TRACKING_PASSWORD"] = DAGSHUB_TOKEN
        dagshub.init(repo_owner=DAGSHUB_USER, repo_name=DAGSHUB_REPO, mlflow=True)
        return f"DagsHub: {DAGSHUB_USER}/{DAGSHUB_REPO}"
    except Exception as e:
        st.warning(f"DagsHub unreachable ({type(e).__name__}); using local mlruns/")
        return _use_local_mlruns()


@st.cache_resource(show_spinner="Loading champion model from MLflow...")
def load_champion():
    setup_mlflow()
    uri = f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}"
    try:
        return mlflow.sklearn.load_model(uri), uri
    except Exception:
        prod_uri = f"models:/{REGISTERED_MODEL_NAME}/Production"
        return mlflow.sklearn.load_model(prod_uri), prod_uri


def predict_df(model, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["prediction"] = model.predict(df).astype(int)
    try:
        out["probability"] = model.predict_proba(df)[:, 1]
    except Exception:
        out["probability"] = np.nan
    return out


@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


# ----------------------------------- one-time per-session "tab visit" logs --
def log_once(key: str, action_type: str, details: dict) -> None:
    if not st.session_state.get(key):
        log_action(action_type, details)
        st.session_state[key] = True


# =================================================================== TABS ===
st.title("🚢 AI-BI Titanic Application")
tab_info, tab_single, tab_batch, tab_ai, tab_dash = st.tabs(
    ["📌 Project info", "🎯 Single prediction", "📁 Batch upload",
     "🤖 Gemini AI", "📊 Dashboard"]
)

# ------------------------------------------------------------- 1. PROJECT ----
with tab_info:
    log_once("logged_info", "view_info", {"tab": "project_info"})
    st.header("Project information")
    st.markdown("""
**ai-bi-app** — end-to-end Business Intelligence + ML demo on the Titanic dataset.

**Stack**
- Streamlit UI · scikit-learn · XGBoost
- MLflow + DagsHub for experiment tracking & model registry
- Gemini API for natural-language data analysis
- Plotly for interactive charts

**Workflow**
1. `ml/train.py` trains RandomForest, LogisticRegression, XGBoost
2. Best model (by F1) is registered as **`champion`** in the MLflow registry
3. This app loads the champion to serve predictions
4. All user actions are appended to `logs/predictions.csv`
    """)
    c1, c2, c3 = st.columns(3)
    c1.metric("Tracking", setup_mlflow())
    c2.metric("Model", f"{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")
    c3.metric("Actions logged", count_actions())

# -------------------------------------------------------- 2. SINGLE PREDICT --
with tab_single:
    st.header("Single passenger prediction")
    try:
        model, uri = load_champion()
        st.success(f"Loaded: `{uri}`")
    except Exception as e:
        st.error(f"Could not load champion model: {e}")
        model = None

    c1, c2, c3 = st.columns(3)
    with c1:
        pclass = st.selectbox("Pclass", [1, 2, 3], index=2)
        sex = st.selectbox("Sex", ["male", "female"])
    with c2:
        age = st.slider("Age", 0, 100, 30)
        sibsp = st.number_input("SibSp", 0, 10, 0)
    with c3:
        parch = st.number_input("Parch", 0, 10, 0)
        fare = st.number_input("Fare", 0.0, 600.0, 32.0)
    embarked = st.selectbox("Embarked", ["S", "C", "Q"])

    if st.button("Predict", type="primary", disabled=model is None):
        features = {
            "Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
            "Parch": parch, "Fare": fare, "Embarked": embarked,
        }
        result = predict_df(model, pd.DataFrame([features]))
        pred = int(result["prediction"].iloc[0])
        prob = float(result["probability"].iloc[0])

        m1, m2 = st.columns(2)
        m1.metric("Survived", "✅ Yes" if pred == 1 else "❌ No")
        m2.metric("Probability", f"{prob:.1%}")

        log_action("single_prediction", {
            "features": features,
            "prediction": pred,
            "probability": round(prob, 4),
            "model_uri": uri,
        })
        st.caption(f"Logged to `{LOG_FILE.name}`")

# -------------------------------------------------------------- 3. BATCH -----
with tab_batch:
    st.header("Batch prediction from CSV")
    st.caption("Expected columns: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded)
            st.write("Preview:", df_in.head())

            try:
                model, uri = load_champion()
            except Exception as e:
                st.error(f"Could not load model: {e}")
                model = None

            if model is not None and st.button("Run batch prediction", type="primary"):
                preds = predict_df(model, df_in)
                st.success(f"Predicted {len(preds)} rows")
                st.dataframe(preds, width="stretch")

                log_action("batch_prediction", {
                    "filename": uploaded.name,
                    "rows": len(preds),
                    "predicted_survival_rate": round(float(preds["prediction"].mean()), 4),
                    "avg_probability": round(float(preds["probability"].mean()), 4),
                    "model_uri": uri,
                })
                st.caption(f"Logged to `{LOG_FILE.name}`")

                st.download_button(
                    "Download predictions CSV",
                    preds.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

# -------------------------------------------------------- 4. GEMINI AI -------
with tab_ai:
    st.header("Gemini AI analysis")
    if not GEMINI_API_KEY:
        st.warning("Set `GEMINI_API_KEY` in `.env` to use this tab.")
    else:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            model_name = st.selectbox(
                "Gemini model",
                ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-pro"],
                index=0,
            )

            df = load_raw()
            st.caption(f"Dataset summary will be sent as context ({df.shape[0]} rows).")
            with st.expander("Context preview"):
                st.dataframe(df.describe(include="all"))

            default_q = (
                "Summarize the key survival patterns in the Titanic dataset. "
                "What factors most influenced survival? Give 5 concise bullet points."
            )
            question = st.text_area("Ask a question about the data", default_q, height=120)

            if st.button("Ask Gemini", type="primary"):
                context = (
                    f"Dataset shape: {df.shape}\n"
                    f"Columns: {list(df.columns)}\n"
                    f"Survival rate: {df['Survived'].mean():.2%}\n\n"
                    f"Descriptive statistics:\n{df.describe(include='all').to_string()}\n\n"
                    f"Question: {question}"
                )
                gm = genai.GenerativeModel(model_name)
                with st.spinner("Asking Gemini..."):
                    resp = gm.generate_content(context)
                st.markdown(resp.text)

                log_action("gemini_query", {
                    "model": model_name,
                    "question": question,
                    "response_preview": (resp.text or "")[:500],
                    "response_length": len(resp.text or ""),
                })
                st.caption(f"Logged to `{LOG_FILE.name}`")
        except ImportError:
            st.error("Run `pip install google-generativeai` to enable this tab.")
        except Exception as e:
            st.error(f"Gemini error: {e}")

# ----------------------------------------------------------- 5. DASHBOARD ----
with tab_dash:
    log_once("logged_dash", "view_dashboard", {"tab": "dashboard"})
    st.header("Dashboard")
    df = load_raw()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Passengers", len(df))
    k2.metric("Survival rate", f"{df['Survived'].mean():.1%}")
    k3.metric("Avg fare", f"${df['Fare'].mean():.2f}")
    k4.metric("Avg age", f"{df['Age'].mean():.1f}")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(
            df, x="Age", color="Survived", nbins=30, barmode="overlay",
            title="Age distribution by survival",
        )
        st.plotly_chart(fig, width="stretch")

        surv_by_class = df.groupby("Pclass")["Survived"].mean().reset_index()
        fig = px.bar(
            surv_by_class, x="Pclass", y="Survived",
            title="Survival rate by class", text_auto=".1%",
        )
        st.plotly_chart(fig, width="stretch")

    with c2:
        surv_by_sex = df.groupby("Sex")["Survived"].mean().reset_index()
        fig = px.bar(
            surv_by_sex, x="Sex", y="Survived", color="Sex",
            title="Survival rate by sex", text_auto=".1%",
        )
        st.plotly_chart(fig, width="stretch")

        fig = px.box(df, x="Pclass", y="Fare", color="Survived",
                     title="Fare distribution by class & survival")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Activity log")
    log_rows = read_log()
    if log_rows:
        log_df = pd.DataFrame(log_rows)
        log_df["details"] = log_df["details"].astype(str)

        a1, a2, a3 = st.columns(3)
        a1.metric("Total actions", len(log_df))
        a2.metric("Predictions", count_actions("single_prediction") + count_actions("batch_prediction"))
        a3.metric("Gemini queries", count_actions("gemini_query"))

        action_counts = log_df["action_type"].value_counts().reset_index()
        action_counts.columns = ["action_type", "count"]
        st.plotly_chart(
            px.bar(action_counts, x="action_type", y="count", title="Actions by type"),
            width="stretch",
        )

        st.dataframe(log_df.tail(20), width="stretch")
    else:
        st.info("No activity logged yet.")
