"""Feature-drift and champion-performance monitoring for MP057."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.mp057.preprocessing import FEATURE_COLUMNS, NUMERIC_FEATURES, prepare_features

PSI_THRESHOLDS = {"stable": 0.10, "moderate": 0.25}
_EPSILON = 1e-6


def _with_missing(values: pd.Series) -> pd.Series:
    return values.astype(object).where(values.notna(), "__MISSING__")


def _numeric_bins(reference: pd.Series, bin_count: int) -> np.ndarray:
    values = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    if not len(values):
        return np.array([-np.inf, np.inf])
    quantiles = np.unique(np.quantile(values, np.linspace(0, 1, bin_count + 1)))
    if len(quantiles) < 2:
        return np.array([-np.inf, np.inf])
    return np.r_[-np.inf, quantiles[1:-1], np.inf]


def _distribution(reference: pd.Series, current: pd.Series, bins: np.ndarray | None,
                  bin_count: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if bins is not None:
        ref_values = pd.to_numeric(reference, errors="coerce")
        cur_values = pd.to_numeric(current, errors="coerce")
        labels = list(map(str, range(len(bins) - 1)))
        ref_bucket = pd.cut(ref_values, bins=bins, labels=labels, include_lowest=True)
        cur_bucket = pd.cut(cur_values, bins=bins, labels=labels, include_lowest=True)
        ref_bucket = ref_bucket.astype(object).where(ref_bucket.notna(), "__MISSING__")
        cur_bucket = cur_bucket.astype(object).where(cur_bucket.notna(), "__MISSING__")
        labels = labels + ["__MISSING__"]
    else:
        ref_bucket = _with_missing(reference).astype(str)
        cur_bucket = _with_missing(current).astype(str)
        labels = sorted(set(ref_bucket) | set(cur_bucket))
    ref_counts = ref_bucket.value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy()
    cur_counts = cur_bucket.value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy()
    return ref_counts, cur_counts, labels


def calculate_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Calculate PSI using reference-derived numeric bins or category levels."""
    if bins < 1:
        raise ValueError("bins must be positive")
    numeric = pd.api.types.is_numeric_dtype(reference) or pd.api.types.is_numeric_dtype(current)
    edges = _numeric_bins(reference, bins) if numeric else None
    expected, actual, _ = _distribution(reference, current, edges, bins)
    expected = np.clip(expected, _EPSILON, None)
    actual = np.clip(actual, _EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def feature_psi(reference: pd.DataFrame, current: pd.DataFrame,
                features: list[str] | None = None, bins: int = 10) -> dict[str, float]:
    """Return PSI per feature, with bins derived independently from each reference column."""
    selected = features or [column for column in FEATURE_COLUMNS if column in reference and column in current]
    return {column: calculate_psi(reference[column], current[column], bins) for column in selected}


def psi_interpretation(value: float) -> str:
    if value < PSI_THRESHOLDS["stable"]:
        return "stable"
    if value < PSI_THRESHOLDS["moderate"]:
        return "moderate"
    return "significant"


def evaluate_performance(model: Any, data: pd.DataFrame) -> dict[str, Any]:
    """Evaluate a fitted pipeline on labelled monitoring data."""
    if "metres_per_shift" not in data:
        raise ValueError("monitoring data must contain metres_per_shift")
    predictions = model.predict(prepare_features(data))
    result: dict[str, Any] = {
        "rows": int(len(data)),
        "mae": float(mean_absolute_error(data["metres_per_shift"], predictions)),
    }
    for column in ("shed", "fabric"):
        if column in data:
            result[f"mae_by_{column}"] = {
                str(key): float(mean_absolute_error(group["metres_per_shift"],
                                                     model.predict(prepare_features(group))))
                for key, group in data.assign(_prediction=predictions).groupby(column, dropna=False)
            }
    return result


def generate_reports(train_path: Path, later_path: Path, model_path: Path,
                     report_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate drift and performance JSON reports from real project datasets."""
    train = pd.read_csv(train_path)
    later = pd.read_csv(later_path)
    model = joblib.load(model_path)
    scores = feature_psi(
        prepare_features(train),
        prepare_features(later),
        features=NUMERIC_FEATURES,
    )
    drift = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference": str(train_path),
        "current": str(later_path),
        "method": "PSI with reference quantile bins for numeric features; missing values are a bucket",
        "thresholds": PSI_THRESHOLDS,
        "features": {name: {"psi": value, "status": psi_interpretation(value)}
                     for name, value in scores.items()},
    }
    performance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(later_path),
        "model": str(model_path),
        **evaluate_performance(model, later),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "drift_report.json").write_text(json.dumps(drift, indent=2), encoding="utf-8")
    (report_dir / "performance_report.json").write_text(json.dumps(performance, indent=2), encoding="utf-8")
    return drift, performance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--later", type=Path, default=Path("data/raw/later.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    generate_reports(args.train, args.later, args.model, args.reports)


if __name__ == "__main__":
    main()
