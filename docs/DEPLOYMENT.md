# Deploying to Streamlit Community Cloud

## 1. Prepare the project locally

**Windows, easiest method:** place Kaggle `train.csv` into `data/train.csv` (if not already present) and run:

```powershell
.\START_HERE.bat
```

This creates `.venv`, installs supported dependencies, trains and checks the model, and starts the website. It works with Python 3.11–3.14, and fixes the old pandas 2.2.3 vs Python 3.14 compatibility problem. No administrator privileges, C++ compiler, or manual activation is required.

**Manual method (other systems):**

After downloading Kaggle Titanic **`train.csv`** to `data/train.csv`, from the project root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

Visit the local URL printed by Streamlit (typically http://localhost:8501) and test predictions.

## 2. Verify the model artifacts

Confirm these two exist:

```text
artifacts/model_pipeline.joblib
artifacts/metrics.json
```

**Neither file is in the original ZIP:** both are created by `python train.py` after you supply the Kaggle data.

## 3. Create a GitHub repository

Create an empty repository under your GitHub account, then run:

```bash
git init
git add .
git commit -m "Initial Titanic Streamlit ML app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

`.gitignore` excludes `data/train.csv`; the saved model **is not ignored** and should be committed. Do not commit secrets or personal datasets.

## 4. Deploy

1. Open https://share.streamlit.io and sign in with GitHub.
2. Choose **Create app** / **Deploy an app** (wording can vary).
3. Select your GitHub repository and branch `main`.
4. Set the application entrypoint to **`app.py`**.
5. Choose the **same Python minor version used when training** (e.g., **3.14** if you ran the Windows launcher with Python 3.14) in Streamlit deployment advanced settings. Keep the pinned versions from `requirements.txt`. Note: a `.python-version` or `runtime.txt` file does not reliably configure Community Cloud; use the deployment settings.
6. Set an available custom app name, and deploy.
7. Set the app to **Public** if necessary and test its `https://YOUR-NAME.streamlit.app` URL in a private browsing window.

Community Cloud reads the repository's `requirements.txt` and installs Python dependencies automatically. On future code/model updates, commit and push the changed files, then let the hosted app update/reboot.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| `Missing dataset` when running `train.py` | Put the labeled Titanic `train.csv` in `data/train.csv`. |
| `CSV is missing required columns: ['Survived']` | You likely used Kaggle's unlabeled `test.csv` instead of `train.csv`. |
| Website says model is not trained | Run `python train.py`, then commit/push `artifacts/model_pipeline.joblib`. |
| Package installation fails locally or on Cloud | Use the updated requirements (`pandas==2.3.3`) and Python 3.11–3.14. The old pandas 2.2.3 pin cannot install as a prebuilt wheel on Python 3.14. |
| PowerShell script is blocked | Run `.\START_HERE.bat` instead of directly executing `.ps1`. The batch file sets a temporary process-local policy. |
| Venv is corrupted or has unsupported Python | Delete the project-local `.venv` folder, then rerun `.\START_HERE.bat`. Your data/model files are unaffected. |
| Model artifact fails to load on Cloud | Check `artifacts/metrics.json` for `python_version` and `package_versions`; select matching Cloud Python and redeploy. |
| Error loading a model saved with different sklearn | Retrain using the repository's pinned package versions and re-commit the model. |
| Public URL is unavailable | Confirm deployment succeeded, app visibility, correct repository and entrypoint. |
| Website is slow on first visit | Free apps may sleep when inactive and need to wake up. |

### Official references

- Kaggle competition data: https://www.kaggle.com/competitions/titanic/data
- Streamlit Cloud deployment: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- Streamlit repository layout: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization
- Streamlit Cloud app dependencies: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies

## 6. What still requires your account

The one-command launcher can perform all **local** steps. It **cannot** publish a public URL until you connect your own GitHub account, push the repository (including the saved model), and authorize Streamlit Community Cloud to deploy it. These are account authorization steps; code cannot safely bypass them.
