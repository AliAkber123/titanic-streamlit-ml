# 🚢 Titanic ML Predictor — End-to-End Streamlit Deployment

A small, **GitHub-ready** machine learning application that uses **six inputs** to predict survival on the classic Titanic Kaggle dataset. The repository includes offline training, preprocessing, model evaluation, a Jupyter notebook, automated tests, and a public-ready Streamlit UI.

> **Dataset not included by design.** You said you'd download it later. No model is pre-trained or fabricated. The app displays a friendly missing-model message until you train it on the authentic Kaggle data.

## ⭐ Windows: One command does everything locally

Open PowerShell **inside this folder**, then run:

```powershell
.\START_HERE.bat
```

This automatically (1) finds Python 3.11–3.14, (2) creates a local `.venv`, (3) installs compatible packages, (4) **retrains using `data/train.csv` if present**, (5) tests the saved model, and (6) launches Streamlit at **http://localhost:8501**. You do **not** need to activate the environment, change PowerShell's permanent execution policy, or install a C++ compiler.

**If you already trained the model:** Unzip this update **over your existing `titanic-streamlit-ml` project directory**; this ZIP contains **no CSV and no trained model** so existing `data/train.csv` and `artifacts/model_pipeline.joblib` are preserved. Then run `.\START_HERE.bat`. If you don't yet have the data, the UI will display download instructions until you add it.

The previous `pandas==2.2.3` pin caused Windows Python 3.14 to attempt a failing source compilation. This updated project uses **`pandas==2.3.3`**, which ships compatible Windows wheels for Python 3.14. Both Python 3.12 and 3.14 are supported; choose the **same Python minor version** in Streamlit Cloud deployment as local training when possible.

## 1. Get the Kaggle dataset later

Visit **https://www.kaggle.com/competitions/titanic/data**. Sign in and accept the competition rules if prompted. Download the data and extract the **labeled** `train.csv` file to:

```text
titanic-streamlit-ml/data/train.csv
```

**Do not use** the competition's `test.csv` for training: it has no `Survived` labels. `.gitignore` keeps raw CSVs out of GitHub.

## 2. Install the project

**Python:** 3.12–3.14 are supported (or 3.11). On Windows use `START_HERE.bat` above instead of these manual steps. Open a terminal in this project folder.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 3. Train the ML model

After you've placed `data/train.csv`:

```bash
python train.py
```

This automatically:
1. Selects exactly **Pclass, Sex, Age, SibSp, Fare, Embarked**.
2. Makes a reproducible, stratified 80/20 train/validation split.
3. Learns imputation, scaling, and one-hot encoding **only from training data**.
4. Trains Logistic Regression and evaluates accuracy, precision, recall, F1, ROC AUC, and confusion matrix.
5. Saves `artifacts/model_pipeline.joblib` and `artifacts/metrics.json`.

Alternative input/output paths:

```bash
python train.py --data /path/to/train.csv --out artifacts
```

## 4. Launch the local web app

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501** (or the URL shown in your terminal). Enter six passenger values and press **Predict survival**. The UI displays the predicted class and estimated probability.

## 5. Deploy and obtain a public URL

Push your project to GitHub, **including the generated model artifact**, but not the raw CSV. Open **https://share.streamlit.io**, select your repository and `app.py`, choose the same Python minor version used for local model training (e.g., 3.14), then deploy as a public app.

Your public URL will look like:

```text
https://YOUR-APP-NAME.streamlit.app
```

This example is a pattern, not an active URL. See **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** for detailed steps.

## 6. Explore the small Jupyter notebook

The notebook **`notebooks/01_titanic_small_steps.ipynb`** breaks the project into short, clearly labeled code/Markdown cells. It imports shared training helpers, so notebook training uses the **same model pipeline** as `train.py`.

```bash
python -m pip install -r requirements-dev.txt
jupyter lab
```

Open the notebook and run cells from top to bottom after adding the CSV.

## 7. Run automated checks (no Kaggle data needed)

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests create **temporary synthetic test fixtures** solely for verifying the code; they do not make or export a real trained model.

## 8. Files and responsibilities

```text
titanic-streamlit-ml/
├── WINDOWS_QUICK_START.md         # Fix + replacement instructions
├── START_HERE.bat                 # One command for Windows setup + launch
├── START_HERE.ps1                 # Setup/training implementation
├── verify_environment.py         # Package + saved-model smoke test
├── app.py                         # Streamlit web UI + prediction
├── train.py                       # Training CLI
├── src/
│   ├── ml_pipeline.py             # Feature names, validation, sklearn pipeline
│   └── training.py                # Split, fit, evaluate, save artifacts
├── notebooks/
│   └── 01_titanic_small_steps.ipynb  # Short explanatory notebook cells
├── data/
│   └── README.md                  # Put Kaggle train.csv here later
├── artifacts/
│   └── README.md                  # Generated model + metric files go here
├── docs/
│   ├── ARCHITECTURE.md             # Architecture diagrams and explanations
│   └── DEPLOYMENT.md               # GitHub + Streamlit public URL steps
├── tests/
│   └── test_pipeline.py           # Local, data-independent tests
├── .github/workflows/ci.yml       # Runs tests on GitHub pushes
├── .streamlit/config.toml         # App theme
├── requirements.txt               # Cloud/runtime dependencies
├── requirements-dev.txt           # Notebook and testing dependencies
└── .gitignore                     # Keep dataset and secrets out of Git
```

## 9. Inference architecture

```text
[Public browser]
      ↓ six feature values
[Streamlit app.py form]
      ↓ validated 1-row DataFrame
[model_pipeline.joblib]
      ↓ fitted imputers + scaler/encoder + logistic regression
[Predicted outcome and probability]
      ↓
[Rendered on the public website]
```

No backend API, external database, Docker image, or paid cloud is necessary for this simple demonstration.

### Notes and limits

- Scikit-learn `joblib` deserialization is unsafe for untrusted files; only load your own model artifacts.
- Always use compatible sklearn/Python versions when training and deploying. The project pins sklearn and other core ML dependencies.
- Kaggle Titanic data is historical and small; predictions are educational, not causal or safety guarantees.
- Free Streamlit hosting has resource limits and apps can sleep after inactivity.
- Raw input values are not saved to a database.

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the detailed training and inference pipelines.
