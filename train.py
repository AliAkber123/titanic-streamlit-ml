"""03 | Command-line entrypoint for OFFLINE training.

Run from the project root:
    python train.py
or:
    python train.py --data /path/to/train.csv --out artifacts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.training import train_model

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Titanic 6-feature model")
    parser.add_argument(
        "--data", type=Path, default=PROJECT_ROOT / "data" / "train.csv"
    )
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "artifacts"
    )
    args = parser.parse_args()

    results = train_model(csv_path=args.data, output_dir=args.out)
    print("\nTraining complete. Validation metrics:")
    print(json.dumps(results, indent=2))
    print(f"\nSaved model: {args.out / 'model_pipeline.joblib'}")
    print(f"Saved metrics: {args.out / 'metrics.json'}")


if __name__ == "__main__":
    main()
