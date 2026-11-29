# Dhruv implementation

## What was implemented

- PSI feature drift monitoring and champion performance reporting.
- Champion-safe V2 retraining with chronological 70/30 evaluation and MLflow tracking.
- Holdout prediction generation with strict schema and order validation.
- Focused tests for PSI, performance, splitting, promotion-related interfaces, and holdout output.
- Dataset-quality findings inventory in `reports/findings.yaml`.

## Files

Created: `src/mp057/monitoring.py`, `src/mp057/retrain.py`,
`src/mp057/predict_holdout.py`, `reports/findings.yaml`,
`reports/drift_report.json` (when monitoring runs), `reports/performance_report.json`
(when monitoring runs), and `docs/TEAM_HANDOFF.md`.
Tests are in `tests/test_monitoring_retrain_holdout.py`.

## Monitoring and PSI

`monitoring.py` derives numeric quantile bins from the reference training
column and reuses them for `later.csv`. Categorical levels are the union of
reference and current levels. Missing values are an explicit bucket, and
zero proportions are clipped to `1e-6` before calculating
`sum((actual-reference) * ln(actual/reference))`. PSI below 0.10 is stable,
0.10–0.25 is moderate, and at least 0.25 is significant.

The module evaluates the champion with overall MAE and MAE grouped by shed
and fabric and writes timestamped JSON reports.

## Retraining and promotion

`later.csv` is stable-sorted by `date`; the first `int(0.7 * n)` rows are
training data and the final rows are evaluation-only. V2 uses the existing
`build_gradient_boosting_pipeline` and the concatenation of original
training data plus the first 70% of later data. Both V1 and V2 are evaluated
on the same final 30%.

V2 is promoted exactly when `V2 MAE <= V1 MAE * 0.85`. The candidate is
written first and the champion is replaced atomically only after evaluation.
The decision and metrics are saved in `reports/retraining_report.json`.

## MLflow and commands

```powershell
python -m src.mp057.monitoring
python -m src.mp057.retrain
python -m src.mp057.predict_holdout
python -m pytest -q
```

Retraining uses the existing `sqlite:///mlflow.db` experiment
`mp057-power-loom`; its run records dataset hashes, row counts, MAEs,
threshold, decision, and the candidate artifact.

## Integration and dependencies

The modules reuse `prepare_features`, `build_gradient_boosting_pipeline`,
the existing `models/model.joblib`, and the existing MLflow setup. No new
dependency was added. The API continues to load `models/model.joblib`.
Holdout output is `predictions/holdout_predictions.csv` with exactly
`record_id,prediction`.

## Limitations

This checkout has DVC pointer files but no configured remote or local DVC
cache, so the actual train/later datasets and dataset-dependent reports
cannot be generated here without restoring those objects. The findings
file records this honestly rather than inventing evidence. Docker and
Kubernetes were not executed in this validation.
