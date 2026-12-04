"""Train, compare, register, and persist the MP057 V1 champion model."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from src.mp057.modeling import (
    build_gradient_boosting_pipeline,
    build_linear_regression_pipeline,
    build_model_pipeline,
)
from src.mp057.preprocessing import FEATURE_COLUMNS, prepare_features
from src.mp057.tracking import (
    calculate_data_hash,
    register_champion_model,
    setup_mlflow,
)

REGISTERED_MODEL_NAME = "MP057-Power-Loom"


def _log_model_run(
    run_name: str,
    model: Any,
    params: dict[str, Any],
    mae: float,
    data_sha256: str,
) -> tuple[str, str]:
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_metric("mae", float(mae))
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )
        return run.info.run_id, model_info.model_uri


def _save_model(model: Any, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=model_path.parent,
        suffix=".joblib",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        joblib.dump(model, temporary_path)
        os.replace(temporary_path, model_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def train_v1(
    train_path: Path,
    model_path: Path = Path("models/model.joblib"),
    original_train_path: Path | None = None,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "mp057-power-loom",
    target: str = "metres_per_shift",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Select a V1 model on a holdout split, refit it, and register it.

    ``train_path`` is the cleaned training CSV. ``original_train_path`` points
    to the untouched supplied CSV used for the required data hash.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one")

    hash_path = original_train_path or train_path
    data_sha256 = calculate_data_hash(hash_path)
    data = pd.read_csv(train_path)
    required_columns = set(FEATURE_COLUMNS) | {target}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"training data is missing columns: {sorted(missing_columns)}")
    if len(data) < 2:
        raise ValueError("at least two training rows are required")

    features = prepare_features(data)
    labels = pd.to_numeric(data[target], errors="raise")
    if labels.isna().any() or not np.isfinite(labels.to_numpy(dtype=float)).all():
        raise ValueError("training target must contain finite values only")

    train_indices, evaluation_indices = train_test_split(
        np.arange(len(data)),
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    X_train = features.iloc[train_indices]
    X_evaluation = features.iloc[evaluation_indices]
    y_train = labels.iloc[train_indices]
    y_evaluation = labels.iloc[evaluation_indices]

    setup_mlflow(tracking_uri, experiment_name)
    candidates = [
        ("linear_regression", build_linear_regression_pipeline, {"fit_intercept": True}),
        (
            "random_forest",
            build_model_pipeline,
            {"n_estimators": 200, "random_state": random_state, "n_jobs": -1},
        ),
        (
            "gradient_boosting",
            build_gradient_boosting_pipeline,
            {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3,
             "random_state": random_state},
        ),
    ]

    evaluations: list[dict[str, Any]] = []
    for model_name, build_pipeline, hyperparameters in candidates:
        candidate = build_pipeline() if model_name == "linear_regression" else build_pipeline(random_state)
        candidate.fit(X_train, y_train)
        mae = float(mean_absolute_error(y_evaluation, candidate.predict(X_evaluation)))
        candidate_params = {
            "model_algorithm": type(candidate.named_steps["model"]).__name__,
            "random_state": random_state,
            "test_size": test_size,
            "target": target,
            "feature_columns": ",".join(FEATURE_COLUMNS),
            "training_rows": len(train_indices),
            "evaluation_rows": len(evaluation_indices),
            **hyperparameters,
            **{
                f"model_{key}": value
                for key, value in candidate.named_steps["model"].get_params(deep=False).items()
            },
        }
        _log_model_run(
            run_name=f"{model_name}_v1",
            model=candidate,
            params=candidate_params,
            mae=mae,
            data_sha256=data_sha256,
        )
        evaluations.append({
            "name": model_name,
            "build_pipeline": build_pipeline,
            "mae": mae,
            "params": candidate_params,
        })

    best = min(evaluations, key=lambda result: result["mae"])
    champion = (
        best["build_pipeline"]()
        if best["name"] == "linear_regression"
        else best["build_pipeline"](random_state)
    )
    champion.fit(features, labels)
    final_params = {
        **best["params"],
        "fit_scope": "all_cleaned_training_rows_after_model_selection",
        "selection_metric": "holdout_mae",
    }
    _, model_uri = _log_model_run(
        run_name=f"{best['name']}_v1_champion",
        model=champion,
        params=final_params,
        mae=best["mae"],
        data_sha256=data_sha256,
    )
    _save_model(champion, model_path)
    registered_version = register_champion_model(model_uri, REGISTERED_MODEL_NAME)

    return {
        "selected_model": best["name"],
        "validation_mae": best["mae"],
        "data_sha256": data_sha256,
        "training_rows": len(data),
        "registered_model": REGISTERED_MODEL_NAME,
        "registered_version": registered_version,
        "champion_alias": "champion",
        "model_path": str(model_path),
        "experiments": [
            {"model": result["name"], "mae": result["mae"]}
            for result in evaluations
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--train", type=Path)
    parser.add_argument("--original-train", type=Path)
    parser.add_argument("--model-out", type=Path, default=Path("models/model.joblib"))
    args = parser.parse_args()

    with args.params.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    data_config = config["data"]
    model_config = config["model"]
    tracking_config = config["tracking"]
    train_path = args.train or Path(data_config["train_path"])
    result = train_v1(
        train_path=train_path,
        model_path=args.model_out,
        original_train_path=args.original_train,
        tracking_uri=tracking_config["tracking_uri"],
        experiment_name=tracking_config["experiment_name"],
        target=model_config["target"],
        test_size=float(model_config["test_size"]),
        random_state=int(model_config["random_state"]),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()