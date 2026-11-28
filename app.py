"""04 | Streamlit website: six inputs -> saved preprocessing -> model -> result.

IMPORTANT: The app never trains. Train locally first with `python train.py`.
Once trained, commit artifacts/model_pipeline.joblib to GitHub for deployment.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st

from src.ml_pipeline import make_passenger_row

# 04.1 | File paths resolve relative to app.py, not the current working directory.
ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "artifacts" / "model_pipeline.joblib"
METRICS_FILE = ROOT / "artifacts" / "metrics.json"

st.set_page_config(
    page_title="Titanic | Survival Predictor",
    page_icon="🚢",
    layout="centered",
)


# 04.2 | Load the trusted, locally trained artifact once per Streamlit process.
@st.cache_resource(show_spinner="Loading trained model...")
def load_pipeline(model_path: str):
    return joblib.load(model_path)


def load_metrics() -> dict:
    if METRICS_FILE.is_file():
        try:
            return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


# 04.3 | Interface heading and project explanation.
st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter **6 passenger details** to see the model's estimated "
    "survival probability. The model uses the classic Kaggle Titanic dataset."
)
st.caption("Educational ML demonstration — not a real-world safety assessment.")

# 04.4 | Sidebar shows published evaluation results if available.
metrics = load_metrics()
with st.sidebar:
    st.header("About this model")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Features:** 6")
    st.write("**Pipeline:** Imputation → Scaling/Encoding → Prediction")
    if metrics:
        st.divider()
        st.subheader("Held-out validation")
        st.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        st.metric("F1 score", f"{metrics.get('f1', 0):.3f}")
        st.caption(f"Validation rows: {metrics.get('validation_rows', 'N/A')}")
    st.divider()
    st.markdown("[Get the Kaggle Titanic dataset](https://www.kaggle.com/competitions/titanic/data)")
    st.caption("See README.md in this repository for setup and deployment steps.")

# 04.5 | Explain the missing-model case instead of crashing.
if not MODEL_FILE.is_file():
    st.warning("**Model not trained yet.** The website is ready, but needs a saved model.")
    st.code("python train.py", language="bash")
    st.info(
        "First download Kaggle Titanic **train.csv** into **data/train.csv**. "
        "Run the command above locally, then commit the generated "
        "**artifacts/model_pipeline.joblib** to your GitHub repository. "
        "Detailed steps are in README.md."
    )

# 04.6 | Public-facing form: exactly 6 inputs.
with st.form("prediction_form"):
    st.subheader("Passenger information")
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox(
            "Passenger class", options=[1, 2, 3],
            format_func=lambda v: f"{v}{'st' if v == 1 else 'nd' if v == 2 else 'rd'} class",
        )
        age = st.number_input("Age (years)", min_value=0.0, max_value=100.0, value=28.0, step=1.0)
        fare = st.number_input(
            "Ticket fare (£, historical)", min_value=0.0,
            max_value=600.0, value=75.0, step=1.0,
        )
    with right:
        sex = st.selectbox("Sex (as recorded in dataset)", ["female", "male"])
        sibsp = st.number_input(
            "Siblings / spouses aboard", min_value=0, max_value=10, value=1, step=1
        )
        embarked_label = st.selectbox(
            "Port of embarkation",
            ["Southampton", "Cherbourg", "Queenstown"],
        )
    submitted = st.form_submit_button("Predict survival", type="primary", use_container_width=True)

# 04.7 | Validated input -> entire saved pipeline -> output.
if submitted:
    if not MODEL_FILE.is_file():
        st.error("Add the Kaggle data and run `python train.py` before predicting.")
    else:
        try:
            embarking = {"Southampton": "S", "Cherbourg": "C", "Queenstown": "Q"}
            passenger = make_passenger_row(
                pclass=pclass,
                sex=sex,
                age=age,
                sibsp=sibsp,
                fare=fare,
                embarked=embarking[embarked_label],
            )
            model = load_pipeline(str(MODEL_FILE))
            prediction = int(model.predict(passenger)[0])
            # Target 1 = survived; sklearn's classes_ are [0, 1] here.
            positive_class_index = list(model.classes_).index(1)
            probability = float(model.predict_proba(passenger)[0, positive_class_index])
        except (ValueError, TypeError, OSError, KeyError) as error:
            st.error(f"Prediction failed: {error}")
        else:
            st.divider()
            st.subheader("Prediction result")
            if prediction == 1:
                st.success("**Predicted outcome: Survived**")
            else:
                st.warning("**Predicted outcome: Did not survive**")
            st.metric("Estimated probability of survival", f"{probability:.1%}")
            st.progress(min(max(probability, 0.0), 1.0))
            with st.expander("View values sent to the ML pipeline"):
                st.dataframe(passenger, use_container_width=True, hide_index=True)
            st.caption(
                "This percentage is a model estimate for a historical dataset, "
                "not a guarantee. It depends on the training data and model assumptions."
            )

# 04.8 | Architecture footnote for curious visitors.
st.divider()
st.caption(
    "Browser → Streamlit form → Input validation → Saved sklearn "
    "preprocessing pipeline → Classification model → Prediction on this page"
)
