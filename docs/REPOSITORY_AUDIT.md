# Repository Audit

## Scope and baseline

- Repository: `anuRAG-ml/SCSE3040-G066-MP057`.
- The local checkout matched GitHub HEAD
  `64b61a2f4e8778bdb8a992a4c25cedaac355cc75` before edits.
- The worktree was clean before this task.
- `PROBLEM.md`, `STUDENT_HANDBOOK.md`, `GROUP.md`, and the supplied ZIP are
  not present in the workspace.

## Existing implementation

- `src/mp057/preprocessing.py` selects the eight required features, replaces
  `thread_count == -1` with a missing value, and normalizes known fabric
  spelling variants. `src/mp057/modeling.py` keeps preprocessing inside
  scikit-learn pipelines with numeric imputation/scaling and categorical
  imputation/one-hot encoding.
- `app/main.py` loads `models/model.joblib`, implements `/health` and
  `/predict`, and validates loom age and power-cut limits. Existing API tests
  cover health, successful predictions, invalid limits, and request logging.
- `src/mp057/monitoring.py`, `src/mp057/retrain.py`, and
  `src/mp057/predict_holdout.py` contain PSI/performance reports, a
  chronological 70/30 retraining split, promotion logic, and ordered
  two-column holdout output.
- `mlflow.db` contains the `mp057-power-loom` experiment, a registered model,
  two registered versions, and a `champion` alias. Run records reference
  absolute artifact paths from another computer. Their stored scores and
  hashes cannot be tied independently to the unavailable CSVs and are not
  treated as verified results.
- `Dockerfile` uses `python:3.12-slim`, installs requirements before copying
  source, exposes port 8000, starts Uvicorn on `0.0.0.0:8000`, and copies the
  model. `.dockerignore` keeps `models/` in the build context.
- `.github/workflows/ci.yml` runs on pushes and pull requests, installs
  `requirements.txt`, runs pytest, and builds an image. This is configuration
  evidence only; no GitHub Actions run was observed.

## Changes in this worktree

- Added `src/mp057/training.py` for deterministic three-model V1 evaluation,
  MAE selection, full-data refit, source CSV SHA-256 logging, joblib save, and
  MLflow registration with the `champion` alias.
- Added complete estimator hyperparameter logging and a shared registry helper
  in `src/mp057/tracking.py`.
- Made API input validation reject extra fields and added a regression test.
- Aligned Kubernetes with four `mp057-api:1.0` replicas, the `mp057-svc`
  service, port 80 to 8000, and readiness/liveness initial delays of 5 and 15
  seconds.
- Restricted generated PSI reports to numeric model inputs. Retraining now
  logs its model artifact, uses an explicit 15% threshold, updates the alias
  when promoting, and records measured decision details in
  `reports/findings.yaml`.
- Expanded `README.md` with the training, MLflow, monitoring, API, deployment,
  team, and Anchit viva runbooks.

## Incomplete or blocking items

- `data/raw/train.csv` and `data/raw/later.csv` are absent; only DVC pointer
  files exist. `.dvc/config` is empty, the local cache has no data objects, and
  DVC is unavailable. The untouched training CSV hash cannot be confirmed;
  data-dependent training, monitoring, retraining, and findings are not
  complete.
- `reports/findings.yaml` correctly marks dataset-dependent evidence pending.
  The checked-in preprocessing handles feature preparation but does not
  establish that all seven required data-quality issues were corrected.
  Aditya's cleaning implementation and the source data are needed to verify
  that contract.
- `models/model.joblib` loads and predicts for the available 250-row holdout
  under the host interpreter, but emits scikit-learn version warnings: the
  artifact was serialized with 1.9.1 while the active Python 3.14 environment
  has 1.8.0. Python 3.12.10 exists, but project dependencies are not installed
  there.
- The initial `python -m pytest -q` failed because pytest is absent from the
  active interpreter. Changed Python files passed `py_compile`; the full test
  suite and MLflow registry calls remain unverified.
- Docker and kubectl are unavailable, so image build, container startup, and
  Kubernetes API validation were not run. No CI status is claimed.

## Required handoffs

1. Provide the original project ZIP or restore the group's DVC objects and
   configure its remote.
2. Provide `PROBLEM.md`, `STUDENT_HANDBOOK.md`, and `GROUP.md` to verify the
   exact rubric and group requirements.
3. Confirm the cleaned training CSV path and untouched source CSV path from
   Aditya's workflow before running V1.
4. Install the pinned requirements in Python 3.12, then run tests, training,
   MLflow registration, monitoring/retraining, and holdout generation.
5. Run Docker/Kubernetes checks where those tools or a suitable cluster are
   available, and inspect the actual GitHub Actions run for CI status.