# Architecture — Titanic ML Deployment

## A. Offline training (run once per model version)

```text
Kaggle Titanic train.csv (downloaded manually)
          │
          ▼
 Windows START_HERE.bat: venv → install → train
          │
          ▼
 src/training.py: inspect required columns and labels
          │
          ▼
 Stratified 80/20 train/validation split
          │
          ▼
 sklearn Pipeline.fit(X_train, y_train)
          ├── Numeric:   median imputation → standard scaling
          ├── Category:  most-frequent imputation → one-hot encoding
          └── Classifier: logistic regression
          │
          ▼
 Evaluate held-out X_validation
          ├── Accuracy, Precision, Recall, F1, ROC AUC
          └── Confusion matrix
          │
          ▼
 artifacts/model_pipeline.joblib + artifacts/metrics.json
          │
          ▼
 Commit model and source to GitHub
```

The model learns the preprocessing statistics **only on the training fold**. The validation fold is not used for fitting; this avoids preprocessing leakage.

## B. Online inference (every form submission)

```text
Public URL: https://YOUR-APP.streamlit.app
          │
          ▼
 User enters exactly 6 values
          │
          ▼
 Streamlit app.py validates input and builds a 1-row DataFrame
          │
          ▼
 Cached artifact: artifacts/model_pipeline.joblib
          │
          ├── Same fitted missing-value imputers
          ├── Same fitted scaler/one-hot mappings
          └── Same trained logistic regression coefficients
          │
          ▼
 Predict survived/not-survived + estimated probability
          │
          ▼
 Render output and probability bar in the browser
```

### No separate API or database

The Streamlit Python process both serves the frontend and makes predictions. For this MVP, there is no FastAPI server, Docker container, AWS, or database.

### Data schema

| Column | Model input | Form control | Pipeline handling |
|---|---|---|---|
| `Pclass` | Passenger class | Dropdown 1–3 | Median + scale |
| `Sex` | Male/female | Dropdown | Most-frequent + one-hot |
| `Age` | Years | Number 0–100 | Median + scale |
| `SibSp` | Family count | Integer 0–10 | Median + scale |
| `Fare` | Historical fare | Number 0–600 | Median + scale |
| `Embarked` | S/C/Q | Dropdown | Most-frequent + one-hot |
| `Survived` | **Target (not input)** | Not in form | 0/1 outcome |

## C. Model and limitation notes

- Baseline classifier: Scikit-learn Logistic Regression, random seed 42.
- Hold-out: 20% stratified validation split from the labeled `train.csv`.
- Probabilities are statistical estimates, not causal conclusions.
- Small historical datasets have limitations and can encode social or demographic biases.
- This demo has no user account system and does not persist submitted inputs.
- Re-training is a *separate* offline action; online prediction never changes model weights.

## D. Reproducible environment

- `requirements.txt` pins packages compatible with Python 3.11–3.14; pandas 2.3.3 fixes the Windows Python 3.14 wheel problem.
- `START_HERE.bat` is the one-command Windows launcher.
- `verify_environment.py` checks the installed environment and tries a saved model prediction.
- `artifacts/metrics.json` stores Python and library versions used during training.
- Deploy to Streamlit Community Cloud using the **same Python minor version** and pinned library versions as your training environment.
