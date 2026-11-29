"""Generate and validate the final holdout prediction CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.mp057.preprocessing import FEATURE_COLUMNS, prepare_features


def generate_holdout_predictions(holdout_path: Path, model_path: Path,
                                 output_path: Path) -> pd.DataFrame:
    data = pd.read_csv(holdout_path)
    required = {"record_id", *FEATURE_COLUMNS}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"holdout data is missing columns: {sorted(missing)}")
    if data["record_id"].isna().any() or not data["record_id"].is_unique:
        raise ValueError("record_id must be present and unique")
    model = joblib.load(model_path)
    predictions = model.predict(prepare_features(data))
    result = pd.DataFrame({"record_id": data["record_id"], "prediction": predictions})
    if len(result) != len(data) or result.isna().any().any():
        raise ValueError("prediction output contains missing or unexpected rows")
    if not pd.api.types.is_numeric_dtype(result["prediction"]):
        raise ValueError("predictions must be numeric")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    written = pd.read_csv(output_path)
    if list(written.columns) != ["record_id", "prediction"] or len(written) != len(data):
        raise ValueError("written prediction schema is invalid")
    if written["record_id"].tolist() != data["record_id"].tolist():
        raise ValueError("record_id order was not preserved")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, default=Path("data/raw/holdout_features.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("predictions/holdout_predictions.csv"))
    args = parser.parse_args()
    print(f"Generated {len(generate_holdout_predictions(args.holdout, args.model, args.output))} predictions")


if __name__ == "__main__":
    main()
