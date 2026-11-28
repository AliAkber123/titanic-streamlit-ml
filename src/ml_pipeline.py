"""01 | Shared schema and ML pipeline used by training and inference.

Key idea: fit preprocessing on training data, then save preprocessing + model
as a single sklearn Pipeline. Streamlit never re-fits the preprocessing.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 01.1 | Input schema: EXACTLY six Kaggle Titanic features.
NUMERIC_FEATURES = ["Pclass", "Age", "SibSp", "Fare"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]
FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Fare", "Embarked"]
TARGET_COLUMN = "Survived"


def build_pipeline() -> Pipeline:
    """01.2 | Create an unfitted, leakage-safe preprocessing + model pipeline."""
    numeric_steps = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, NUMERIC_FEATURES),
            ("categorical", categorical_steps, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def make_passenger_row(
    pclass: int,
    sex: str,
    age: float,
    sibsp: int,
    fare: float,
    embarked: str,
) -> pd.DataFrame:
    """01.3 | Validate UI values and return one model-ready row.

    Names, ordering, and categorical labels match Kaggle's train.csv.
    The saved sklearn pipeline handles imputation, encoding, and scaling.
    """
    if pclass not in (1, 2, 3):
        raise ValueError("Passenger class must be 1, 2, or 3.")
    if sex not in ("male", "female"):
        raise ValueError("Sex must be 'male' or 'female'.")
    if not (0 <= age <= 100):
        raise ValueError("Age must be between 0 and 100.")
    if not (0 <= sibsp <= 10):
        raise ValueError("Siblings/spouses must be between 0 and 10.")
    if not (0 <= fare <= 600):
        raise ValueError("Fare must be between 0 and 600.")
    if embarked not in ("S", "C", "Q"):
        raise ValueError("Embarkation port must be S, C, or Q.")

    return pd.DataFrame(
        [
            {
                "Pclass": int(pclass),
                "Sex": sex,
                "Age": float(age),
                "SibSp": int(sibsp),
                "Fare": float(fare),
                "Embarked": embarked,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
