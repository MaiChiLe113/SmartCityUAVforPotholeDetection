# Smart City UAV for Pothole Detection

COS40007 Artificial Intelligence Engineering, Group 1 (Le Mai Chi, Hoang Huu Hoan, Tran Minh Hai).

This repository holds the model pipeline (YOLO dataset build, training, evaluation, threshold tuning, automated
retraining and monitoring) and the UAV app that uses it (FastAPI backend, mock UAV fleet, Raspberry Pi edge
gateway and Next.js dashboard).

The model detects four road-damage classes: D00 longitudinal crack, D10 transverse crack, D20 alligator crack,
and D40 pothole.

## Repository layout

```
backend/
  config.py        every changeable value: paths, dataset v1 split, training, thresholds, monitoring
  ml/              logic: dataset v1 build, grouping and near-duplicate checks, training, evaluation,
                   thresholds, drift monitoring, promotion
  run/             entry points that only wire ml/ functions together (python -m run.<name>)
  app/             FastAPI API: resident reports with the YOLO pre-check, review, dispatch, fleet
  sim/ edge/       mock UAV flight and energy model, Pi edge gateway worker and benchmark
  tests/           unit tests (run in CI without torch or ultralytics)
frontend/          Next.js 15 resident and monitor app
docs/
  architecture.md  stack review and decision records (ADR-001 to ADR-007)
  data/            dataset v1 sources, grouping rules and split counts
  training/        training records for the prototype and YOLO26n v1
  uav-app.md       API, fleet simulator and dashboard setup
  archive/         earlier handoff and planning notes, kept for reference
.github/workflows/
  ci.yml           ruff and pytest on every pull request
  retrain.yml      retraining and monitoring on new data, weekly, or on demand
```

## Current model

YOLO26n v1, trained from COCO weights on dataset v1 (`docs/training/yolo26n-v1.md`):

| Set | Images | mAP50 | mAP50-95 |
|---|---|---|---|
| Validation | 3,982 | 0.603 | 0.303 |
| Test (frozen) | 4,039 | 0.607 | 0.309 |

Dataset v1 is a grouped 70/15/15 split. Copies, near-duplicates and tiles of one UAV frame always stay on the
same side, and the test set is locked by sha256 (`backend/data/interim_v1/test_lock.json`).

## Setup

Python 3.11. Training needs an NVIDIA GPU.

```bash
cd backend
pip install -e ".[dev,ml,dvc]"
cp .env.example .env            # set DEVICE if needed
```

The dataset and weights are versioned with DVC, not git. Get them with `dvc pull` (see
`docs/mlops/retraining.md` for the remote setup).

## Common commands

Run from `backend/`:

```bash
python -m run.build_dataset_v1 build                     # rebuild the dataset v1 split lists
python -m run.train --model yolo26n.pt --data data/interim_v1/data.yaml --name yolo26n-v1
python -m run.tune_thresholds --weights runs/train/yolo26n-v1/weights/best.pt
python -m run.evaluate_v1 --weights runs/train/yolo26n-v1/weights/best.pt   # verifies the test lock first
ruff check . && pytest
```

Rules for this pipeline:

- Choose checkpoints and thresholds on validation only. The test set is scored once per model, after the
  test lock is verified.
- Start training from COCO-pretrained weights or from the current champion, never from prototype runs.
- Never commit datasets, weights or run output.

## Retraining and monitoring

`.github/workflows/retrain.yml` retrains the model when a new labelled batch is pushed
(`backend/data/new/batch_NNN`, versioned with DVC), every week, or on demand:

1. **check** (hosted): finds batches the champion was not trained on, writes a drift and data-quality report,
   and decides whether to retrain.
2. **retrain** on a self-hosted `gpu` runner (`dvc repro`: ingest with leakage checks, warm-start training,
   champion vs challenger on validation, test scored for the record), or a short hosted CPU demo.
3. **promote**: after a reviewer approves the `model-approval` environment, the challenger becomes the
   champion and the change arrives as a pull request.

The GPU job runs on Hai's PC (`hai-rtx3060`), kept on as the team's always-on runner. A full retrain takes
about 90 minutes there; a 1-epoch smoke test (manual run, `smoke` ✓) about 20.

- Runbook, setup and runner hosting on any PC: [docs/mlops/retraining.md](docs/mlops/retraining.md)
- Demo recording guide: [docs/mlops/video-recording.md](docs/mlops/video-recording.md)

## Workflow

Make one branch per change, use Conventional Commit messages (`feat(scope): ...`, `fix:`, `ci:`, `docs:`),
and merge into `main` through a pull request with passing checks.

## UAV app: API, fleet simulator, edge gateway and dashboard

Residents upload a pothole or crack photo; the API runs the YOLO26n v1 pre-check (`backend/app/services/detector.py`)
before a monitor confirms the report and a mock drone is dispatched. The fleet, flights and edge results are
simulated. Setup, commands and the demo walkthrough: [docs/uav-app.md](docs/uav-app.md). Dispatch design
(SSD, early exit, gateway governor): [docs/fleet-plan.md](docs/fleet-plan.md).
