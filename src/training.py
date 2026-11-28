"""02 | One offline training workflow, shared by CLI and notebook."""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.ml_pipeline import FEATURE_COLUMNS, TARGET_COLUMN, build_pipeline


# 02.1 | This validation happens BEFORE the train/test split.
def load_labeled_data(csv_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing dataset: {path}\n"
            "Download Titanic's train.csv from Kaggle and save it as data/train.csv. "
            "See README.md."
        )

    dataset = pd.read_csv(path)
    needed = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [name for name in needed if name not in dataset.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    # Training requires known labels. Titanic's Kaggle test.csv has no labels.
    dataset = dataset.dropna(subset=[TARGET_COLUMN])
    labels = pd.to_numeric(dataset[TARGET_COLUMN], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("'Survived' must contain only 0 and 1.")
    if len(dataset) < 40 or labels.value_counts().min() < 2 or labels.nunique() != 2:
        raise ValueError("Need at least 40 labeled rows and both outcome classes.")

    features = dataset[FEATURE_COLUMNS].copy()
    # Preserve NaN values for the fitted imputers; coerce numeric malformed cells.
    for column in ("Pclass", "Age", "SibSp", "Fare"):
        features[column] = pd.to_numeric(features[column], errors="coerce")
    for column in ("Sex", "Embarked"):
        features[column] = features[column].astype("object")

    return features, labels.astype(int)


# 02.2 | Split -> fit -> evaluate -> save artifacts.
def train_model(
    csv_path: str | Path = "data/train.csv",
    output_dir: str | Path = "artifacts",
) -> dict:
    X, y = load_labeled_data(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    fitted_pipeline = build_pipeline()
    fitted_pipeline.fit(X_train, y_train)  # Preprocessing learns on X_train ONLY.

    predicted_labels = fitted_pipeline.predict(X_test)
    survival_probability = fitted_pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "algorithm": "LogisticRegression",
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "package_versions": {
            name: version(name)
            for name in ("scikit-learn", "pandas", "numpy", "joblib")
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "total_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_test)),
        "random_seed": 42,
        "accuracy": round(float(accuracy_score(y_test, predicted_labels)), 4),
        "precision": round(float(precision_score(y_test, predicted_labels, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predicted_labels, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predicted_labels, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, survival_probability)), 4),
        "confusion_matrix": confusion_matrix(y_test, predicted_labels, labels=[0, 1]).tolist(),
    }

    artifacts = Path(output_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_pipeline, artifacts / "model_pipeline.joblib")
    (artifacts / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics
