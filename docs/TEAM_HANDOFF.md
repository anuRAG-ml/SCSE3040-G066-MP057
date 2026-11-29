# Team handoff

## Current state

The existing API, preprocessing, champion artifact, MLflow database, CI,
Dockerfile, and Kubernetes manifests remain unchanged. Dhruv's additions
are isolated to monitoring, retraining, holdout generation, reports, and
tests.

## Runbook

Restore DVC data first (`dvc pull` with the project remote configured), then:

```powershell
python -m src.mp057.monitoring
python -m src.mp057.retrain
python -m src.mp057.predict_holdout
python -m pytest -q
```

Inspect `reports/drift_report.json`, `reports/performance_report.json`, and
`reports/retraining_report.json`. Open the `mp057-power-loom` experiment in
the existing MLflow tracking store (`mlflow ui --backend-store-uri
sqlite:///mlflow.db`) to inspect the retraining run and candidate artifact.

## Stable interfaces and precautions

Do not casually overwrite `models/model.joblib`, `src/mp057/preprocessing.py`,
or the feature names in `FEATURE_COLUMNS`; the API and all three new
workflows depend on them. Retraining only replaces the champion after the
exact threshold check and writes a candidate separately first. The holdout
CSV schema and record order are validated.

## Remaining work

Restore and inspect the DVC datasets, complete evidence-backed data-quality
findings, run the dataset-dependent monitoring/retraining commands, and
decide whether the generated champion should be included in deployment.
Docker/Kubernetes runtime validation and any remaining team API/frontend
work are outside this handoff.

## Testing status

The focused tests cover PSI, missing/new categories, performance grouping,
chronological 70/30 splitting, and holdout schema/order. Existing API and
preprocessing tests should be run with the full suite after DVC restoration.
