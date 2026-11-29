"""Champion-safe V2 retraining and promotion workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.mp057.modeling import build_gradient_boosting_pipeline
from src.mp057.preprocessing import prepare_features
from src.mp057.tracking import setup_mlflow

PROMOTION_FACTOR = 0.85


def should_promote(v1_mae: float, v2_mae: float) -> bool:
    """Return whether V2 meets the required relative improvement threshold."""
    return v2_mae <= v1_mae * PROMOTION_FACTOR


def promote_candidate(candidate_path: Path, champion_path: Path,
                      v1_mae: float, v2_mae: float) -> bool:
    """Atomically promote a previously evaluated candidate, if it qualifies."""
    if not should_promote(v1_mae, v2_mae):
        return False
    with tempfile.NamedTemporaryFile(dir=champion_path.parent, suffix=".joblib", delete=False) as tmp:
        temporary_path = Path(tmp.name)
    shutil.copyfile(candidate_path, temporary_path)
    os.replace(temporary_path, champion_path)
    return True


def chronological_split(data: pd.DataFrame, fraction: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort by date and split into the first fraction and final evaluation rows."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between zero and one")
    if "date" not in data:
        raise ValueError("later data must contain date")
    ordered = data.sort_values("date", kind="mergesort").reset_index(drop=True)
    split_at = int(len(ordered) * fraction)
    if split_at == 0 or split_at == len(ordered):
        raise ValueError("dataset is too small for a 70/30 split")
    return ordered.iloc[:split_at].copy(), ordered.iloc[split_at:].copy()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mae(model: Any, data: pd.DataFrame) -> float:
    return float(mean_absolute_error(data["metres_per_shift"], model.predict(prepare_features(data))))


def retrain(train_path: Path, later_path: Path, champion_path: Path,
            tracking_uri: str = "sqlite:///mlflow.db",
            experiment_name: str = "mp057-power-loom") -> dict[str, Any]:
    """Train and evaluate V2, then atomically replace the champion only if promoted."""
    original = pd.read_csv(train_path)
    first_70, final_30 = chronological_split(pd.read_csv(later_path))
    champion = joblib.load(champion_path)
    v1_mae = _mae(champion, final_30)
    training = pd.concat([original, first_70], ignore_index=True)
    candidate = build_gradient_boosting_pipeline(random_state=42)
    candidate.fit(prepare_features(training), training["metres_per_shift"])
    v2_mae = _mae(candidate, final_30)
    promoted = should_promote(v1_mae, v2_mae)
    candidate_path = champion_path.with_name("model_v2_candidate.joblib")
    joblib.dump(candidate, candidate_path)

    setup_mlflow(tracking_uri, experiment_name)
    with mlflow.start_run(run_name="mp057_retraining_v2") as run:
        mlflow.log_params({
            "original_rows": len(original), "later_rows": len(first_70) + len(final_30),
            "later_training_rows": len(first_70), "later_evaluation_rows": len(final_30),
            "split_fraction": 0.7, "promotion_factor": PROMOTION_FACTOR,
            "train_sha256": _sha256(train_path), "later_sha256": _sha256(later_path),
        })
        mlflow.log_metrics({"v1_mae": v1_mae, "v2_mae": v2_mae,
                            "promotion_threshold": v1_mae * PROMOTION_FACTOR})
        mlflow.set_tag("promotion_decision", "promoted" if promoted else "retained_v1")
        mlflow.log_artifact(str(candidate_path), artifact_path="retraining")

    if promoted:
        promote_candidate(candidate_path, champion_path, v1_mae, v2_mae)

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "v1_mae": v1_mae, "v2_mae": v2_mae,
        "promotion_threshold": v1_mae * PROMOTION_FACTOR,
        "promoted": promoted, "champion_path": str(champion_path),
        "candidate_path": str(candidate_path), "mlflow_run_id": run.info.run_id,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/retraining_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--later", type=Path, default=Path("data/raw/later.csv"))
    parser.add_argument("--champion", type=Path, default=Path("models/model.joblib"))
    args = parser.parse_args()
    print(json.dumps(retrain(args.train, args.later, args.champion), indent=2))


if __name__ == "__main__":
    main()
