# Windows one-command quick start (updated for Python 3.14)

## Already trained the Titanic model?

1. Extract the updated ZIP **into the same parent directory** as your old `titanic-streamlit-ml` folder (for example `D:\ML_Deployment`). Allow Windows to replace code files. The ZIP does **not** contain `train.csv` or a model, so your existing dataset and model are preserved.
2. Open PowerShell in `D:\ML_Deployment\titanic-streamlit-ml`.
3. Run exactly one command:

```powershell
.\START_HERE.bat
```

The launcher finds a supported Python version, creates `.venv`, installs requirements, retrains the model if `data/train.csv` exists, verifies a sample model prediction, and launches the browser at **http://localhost:8501**.

## Why this fixes your pandas error

Your old file pinned `pandas==2.2.3`. It has no Windows wheel for CPython 3.14, causing pip to try building pandas from source. The updated project pins **`pandas==2.3.3`** (Python 3.14-compatible wheel). You do not need to install Python 3.12 to work around this specific error.

## Want the public URL?

After local testing, follow `docs/DEPLOYMENT.md` to commit the repository with `artifacts/model_pipeline.joblib`, connect your GitHub account to Streamlit Community Cloud, choose the same Python minor version as training, and deploy. Account authorization is the only remaining manual step.

## Troubleshooting

- If an old `.venv` is incompatible, delete only `.venv` and rerun the batch file. Don't delete `data` or `artifacts`.
- If the Kaggle CSV is missing, add `data/train.csv` and rerun. The script never invents a dataset.
- To stop the local web app, press `Ctrl+C` in its terminal.
