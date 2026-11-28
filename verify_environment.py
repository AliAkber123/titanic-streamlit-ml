"""05 | Quick local/CI smoke check with no dependency on Kaggle credentials.

Run after setup/training:
    python verify_environment.py

Exits with an error if the saved model cannot be loaded and used for prediction.
If the dataset/model is not present yet, validates dependencies and skips prediction.
"""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib

from src.ml_pipeline import FEATURE_COLUMNS, make_passenger_row

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "artifacts" / "model_pipeline.joblib"


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    for package in ("streamlit", "scikit-learn", "pandas", "numpy", "joblib"):
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError as error:
            raise SystemExit(f"Missing dependency: {package}") from error

    if not MODEL_FILE.is_file():
        print("Model file not found yet: skipping prediction smoke test.")
        print("Download Kaggle Titanic train.csv to data/train.csv and rerun START_HERE.bat.")
        return

    pipeline = joblib.load(MODEL_FILE)  # Trusted artifact created by this repository.
    person = make_passenger_row(1, "female", 28, 1, 75, "S")
    assert list(person.columns) == FEATURE_COLUMNS
    predicted = int(pipeline.predict(person)[0])
    probabilities = pipeline.predict_proba(person)[0]
    assert predicted in (0, 1)
    assert len(probabilities) == 2
    assert abs(float(sum(probabilities)) - 1.0) < 1e-6
    print(f"PASS: Model loaded and predicted class {predicted} (sample fixture).")


if __name__ == "__main__":
    main()
