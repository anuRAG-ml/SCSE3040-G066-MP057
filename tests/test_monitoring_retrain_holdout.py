import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from src.mp057.monitoring import calculate_psi, evaluate_performance, feature_psi
from src.mp057.predict_holdout import generate_holdout_predictions
from src.mp057.retrain import chronological_split, promote_candidate, should_promote


class PredictionModel:
    def predict(self, features):
        return np.arange(len(features), dtype=float)


def _data(rows=10):
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=rows).astype(str),
        "loom_age_yr": range(rows),
        "thread_count": range(100, 100 + rows),
        "power_cuts_min": [1] * rows,
        "weaver_exp_yr": [5] * rows,
        "humidity_pct": [50] * rows,
        "shift_hours": [8] * rows,
        "fabric": ["cotton"] * rows,
        "shed": ["Shed 1"] * rows,
        "metres_per_shift": np.arange(rows, dtype=float),
    })


def test_psi_no_drift_and_numeric_drift():
    reference = pd.Series([1, 2, 3, 4], dtype=float)
    assert calculate_psi(reference, reference) == 0
    assert calculate_psi(reference, pd.Series([100, 101, 102, 103])) > 0


def test_psi_categorical_missing_and_new_category():
    reference = pd.Series(["a", "a", "b", None])
    current = pd.Series(["a", "c", None, "c"])
    assert calculate_psi(reference, current) > 0
    assert feature_psi(pd.DataFrame({"fabric": reference}),
                       pd.DataFrame({"fabric": current}), ["fabric"])["fabric"] > 0


def test_performance_reports_overall_and_shed_mae():
    model = DummyRegressor(strategy="constant", constant=2)
    data = _data(4)
    model.fit(data[["loom_age_yr"]], data["metres_per_shift"])
    # The evaluator uses the project pipeline contract, so provide a small adapter.
    class Adapter:
        def predict(self, features):
            return np.full(len(features), 2)
    result = evaluate_performance(Adapter(), data)
    assert result["mae"] == 1.0
    assert result["mae_by_shed"]["Shed 1"] == 1.0


def test_chronological_70_30_split():
    data = _data(10).sample(frac=1, random_state=4)
    first, last = chronological_split(data)
    assert len(first) == 7
    assert len(last) == 3
    assert first["date"].max() < last["date"].min()


def test_promotion_threshold_and_champion_preservation(tmp_path):
    candidate = tmp_path / "candidate.joblib"
    champion = tmp_path / "champion.joblib"
    candidate.write_bytes(b"v2")
    champion.write_bytes(b"v1")
    assert should_promote(10, 8.5)
    assert not should_promote(10, 8.51)
    assert not should_promote(0, 0)
    assert not promote_candidate(candidate, champion, 10, 8.51)
    assert champion.read_bytes() == b"v1"
    assert promote_candidate(candidate, champion, 10, 8.5)
    assert champion.read_bytes() == b"v2"


def test_holdout_schema_and_record_id_order(tmp_path):
    data = _data(3).drop(columns="metres_per_shift")
    data.insert(0, "record_id", ["R3", "R1", "R2"])
    holdout = tmp_path / "holdout.csv"
    model_path = tmp_path / "model.joblib"
    output = tmp_path / "predictions.csv"
    data.to_csv(holdout, index=False)
    joblib.dump(PredictionModel(), model_path)
    result = generate_holdout_predictions(holdout, model_path, output)
    assert list(result.columns) == ["record_id", "prediction"]
    assert result["record_id"].tolist() == ["R3", "R1", "R2"]
    assert len(pd.read_csv(output)) == 3
