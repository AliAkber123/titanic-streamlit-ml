"""05 | Fast checks with synthetic fixtures; no Kaggle CSV is needed."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.ml_pipeline import FEATURE_COLUMNS, build_pipeline, make_passenger_row
from src.training import train_model


def toy_labeled_dataset(n: int = 60) -> pd.DataFrame:
    """Small deterministic fake fixture for software tests ONLY."""
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "Pclass": rng.integers(1, 4, size=n),
            "Sex": rng.choice(["female", "male"], size=n),
            "Age": rng.integers(2, 70, size=n).astype(float),
            "SibSp": rng.integers(0, 4, size=n),
            "Fare": rng.uniform(5, 150, size=n),
            "Embarked": rng.choice(["S", "C", "Q"], size=n),
            # Balanced labels ensure the stratified holdout includes both classes.
            "Survived": [0, 1] * (n // 2),
        }
    )


def test_schema_has_six_inputs():
    assert FEATURE_COLUMNS == ["Pclass", "Sex", "Age", "SibSp", "Fare", "Embarked"]


def test_form_dataframe():
    row = make_passenger_row(1, "female", 28.0, 1, 75.0, "S")
    assert list(row.columns) == FEATURE_COLUMNS
    assert len(row) == 1


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError, match="Age"):
        make_passenger_row(1, "female", -1, 0, 75, "S")


def test_pipeline_predicts_and_preprocesses_missing_values():
    frame = toy_labeled_dataset()
    frame.loc[0, "Age"] = np.nan
    frame.loc[1, "Embarked"] = np.nan
    model = build_pipeline()
    model.fit(frame[FEATURE_COLUMNS], frame["Survived"])
    sample = make_passenger_row(3, "male", 22, 0, 10, "Q")
    assert model.predict(sample).shape == (1,)
    probability = float(model.predict_proba(sample)[0, 1])
    assert 0 <= probability <= 1


def test_training_writes_model_and_metrics(tmp_path):
    csv = tmp_path / "train.csv"
    out = tmp_path / "model_artifacts"
    toy_labeled_dataset().to_csv(csv, index=False)
    metrics = train_model(csv, out)
    assert (out / "model_pipeline.joblib").is_file()
    assert (out / "metrics.json").is_file()
    assert metrics["train_rows"] == 48
    assert metrics["validation_rows"] == 12
    assert 0 <= metrics["accuracy"] <= 1
    assert json.loads((out / "metrics.json").read_text())["feature_columns"] == FEATURE_COLUMNS


def test_missing_data_explains_how_to_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/train.csv"):
        train_model(tmp_path / "does_not_exist.csv", tmp_path / "out")
