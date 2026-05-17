"""Train Titanic survival models, track with MLflow+DagsHub, register the best as 'champion'."""

import os
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

import xgboost as xgb

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import dagshub

# -------------------------------------------------------------------- paths --
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "titanic.csv"
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------ logging --
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "train.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("train")

# -------------------------------------------------------------------- env ----
load_dotenv(ROOT / ".env")
DAGSHUB_TOKEN = os.getenv("DAGSHUB_TOKEN")
DAGSHUB_USER = os.getenv("DAGSHUB_USER")
DAGSHUB_REPO = os.getenv("DAGSHUB_REPO")

EXPERIMENT_NAME = "titanic-survival"
REGISTERED_MODEL_NAME = "titanic-classifier"
CHAMPION_ALIAS = "champion"
RANDOM_STATE = 42


# ------------------------------------------------------------ data pipeline --
def load_and_clean(path: Path) -> pd.DataFrame:
    log.info("Loading data from %s", path)
    df = pd.read_csv(path)

    drop_cols = [c for c in ["PassengerId", "Name", "Ticket", "Cabin"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    df = df.dropna(subset=["Survived"])
    log.info("Cleaned dataset shape: %s", df.shape)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }


# ---------------------------------------------------------- mlflow tracking --
def setup_tracking() -> None:
    if DAGSHUB_USER and DAGSHUB_REPO and DAGSHUB_TOKEN:
        try:
            os.environ["DAGSHUB_USER_TOKEN"] = DAGSHUB_TOKEN
            os.environ["MLFLOW_TRACKING_USERNAME"] = DAGSHUB_USER
            os.environ["MLFLOW_TRACKING_PASSWORD"] = DAGSHUB_TOKEN
            dagshub.init(repo_owner=DAGSHUB_USER, repo_name=DAGSHUB_REPO, mlflow=True)
            log.info("Tracking on DagsHub: %s/%s", DAGSHUB_USER, DAGSHUB_REPO)
        except Exception as e:
            log.warning("DagsHub unreachable (%s) — falling back to local mlruns/", e)
            mlflow.set_tracking_uri(f"file:{(ROOT / 'mlruns').as_posix()}")
    else:
        mlflow.set_tracking_uri(f"file:{(ROOT / 'mlruns').as_posix()}")
        log.warning("DagsHub env vars missing — using local mlruns/")
    mlflow.set_experiment(EXPERIMENT_NAME)


# ----------------------------------------------------------------- training --
def get_models() -> dict:
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=1.0, random_state=RANDOM_STATE
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_one(name, estimator, preprocessor, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=name) as run:
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)

        mlflow.log_params({"model_type": name, **estimator.get_params(deep=False)})
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=pipe,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            input_example=X_train.head(2),
        )

        log.info("[%s] metrics: %s", name, {k: round(v, 4) for k, v in metrics.items()})
        return {"name": name, "run_id": run.info.run_id, **metrics}


def promote_champion(best: dict) -> None:
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    target = next((v for v in versions if v.run_id == best["run_id"]), None)
    if target is None:
        log.error("Could not find registered version for run_id=%s", best["run_id"])
        return

    try:
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=CHAMPION_ALIAS,
            version=target.version,
        )
        log.info(
            "Set alias '%s' -> %s v%s (%s f1=%.4f)",
            CHAMPION_ALIAS, REGISTERED_MODEL_NAME, target.version, best["name"], best["f1"],
        )
    except Exception as e:
        log.warning("Alias API unavailable (%s); falling back to stage transition.", e)
        client.transition_model_version_stage(
            name=REGISTERED_MODEL_NAME,
            version=target.version,
            stage="Production",
            archive_existing_versions=True,
        )


# --------------------------------------------------------------------- main --
def main() -> None:
    df = load_and_clean(DATA_PATH)
    y = df["Survived"].astype(int)
    X = df.drop(columns=["Survived"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(X_train)
    setup_tracking()

    results = []
    for name, estimator in get_models().items():
        results.append(
            train_one(name, estimator, preprocessor, X_train, X_test, y_train, y_test)
        )

    best = max(results, key=lambda r: r["f1"])
    log.info("Best model: %s (f1=%.4f)", best["name"], best["f1"])
    promote_champion(best)


if __name__ == "__main__":
    main()
