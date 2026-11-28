# Generated model artifacts

Run `python train.py` after adding `data/train.csv`.

Two files will appear here:

- `model_pipeline.joblib` — **fitted** preprocessing + trained classifier in a single object
- `metrics.json` — held-out validation scores, feature schema, and training metadata

These files are **not included yet**, since the actual Kaggle dataset is not included.

**Commit both generated files to GitHub** before deploying on Streamlit Community Cloud. Otherwise the hosted website will run, but it cannot predict.

Security: Only load `joblib` files that you created or trust. Loading an untrusted serialized Python file can execute code.
