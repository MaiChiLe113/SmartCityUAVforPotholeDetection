# Smart City UAV for Pothole Detection: UAV app

COS40007 Artificial Intelligence Engineering, Group 1 (Le Mai Chi, Hoang Huu Hoan, Tran Minh Hai).

Residents pin a pothole on a map and send a photo. The API runs the YOLO26n v1 pre-check on it. A UAV monitor
reviews the report and confirms it, then a mock UAV flies the route and the shared Raspberry Pi edge gateway
(or its mock) confirms the damage. The dashboard shows the fleet and the result.

The upload pre-check uses the real model. The fleet, flights, telemetry and edge results are simulated.

## Repository layout

```
backend/        Python 3.11: ML pipeline (PyTorch + Ultralytics), FastAPI server, mock fleet, edge gateway
  config.py     ★ every changeable value (paths, dataset v1, thresholds, detector, fleet, API)
  ml/build.py   ★ build/compile functions: turn config into ready objects
  run/          ★ entry points: only call build functions (python -m run.<name>)
  ml/           dataset v1, train, evaluate, thresholds, promotion, export, drift, retraining
  app/          FastAPI: routers/ (endpoints), services/ (detector, dispatcher, fleet, flight planner, safety)
  sim/          mock flight, energy model, urban arrivals
  edge/         Raspberry Pi edge gateway worker, thermal model, benchmark
  tests/
frontend/       Next.js 15 (App Router, TypeScript, Tailwind, react-leaflet + OpenStreetMap)
  lib/config.ts ★ every changeable frontend value (API URL, poll intervals, map, upload limits)
  lib/api.ts    one typed function per backend endpoint
  lib/types.ts  mirrors backend/app/schemas.py
  app/          /resident/*, /monitor, /monitor/reports/[id], /monitor/flight-plans/[id], /monitor/dashboard/*
```

**Rule:** values go in `backend/config.py` (or `frontend/lib/config.ts`), logic goes in `ml/`, `app/`,
`sim/`, `edge/`, and `run/` scripts just wire them together. Secrets and machine-specific values go in
`.env` files, never in code.

## 1. Prerequisites

- Python 3.11+ (the team uses the conda env `aistuff`), Node.js 20+, git
- NVIDIA GPU + CUDA for training; the API pre-check also runs on CPU

## 2. Environment files

```bash
cp backend/.env.example backend/.env
cp frontend/.env.local.example frontend/.env.local
```

| File | Variable | Meaning |
|---|---|---|
| `backend/.env` | `DATABASE_URL` | default `sqlite:///./data/app.db` |
| | `DEVICE` | training device: `0`, `0,1`, `cpu`, `mps` |
| | `CORS_ORIGINS` | comma-separated origins allowed to call the API |
| | `MEDIA_DIR` | where uploaded/annotated photos are saved |
| | `DETECTOR` | upload pre-check: `yolo` (real model, default) or `mock` (fake boxes) |
| | `SERVER_WEIGHTS` | weights for the API; empty = `artifacts/models/champion.pt`, else `runs/train/yolo26n-v1/weights/best.pt` |
| | `SERVER_DEVICE` | pre-check device; empty = first GPU if any, or `cpu` |
| `frontend/.env.local` | `NEXT_PUBLIC_API_URL` | backend URL, default `http://localhost:8000` |

## 3. Backend setup

```bash
cd backend
pip install -e ".[ml,dev]"
```

`[ml]` pulls PyTorch and Ultralytics; the API needs it for `DETECTOR=yolo`. With only `.[dev]` installed, set
`DETECTOR=mock`. Run every backend command from `backend/`. Get the champion weights with `dvc pull`
(`docs/mlops/retraining.md`).

## 4. ML pipeline

```bash
python -m run.build_dataset_v1 build                       # dataset v1 split lists and data.yaml
python -m run.train --model yolo26n.pt --smoke              # quick check on a small subset (local GPU)
python -m run.train --model yolo26n.pt --name yolo26n-v1    # uses data/interim_v1/data.yaml
python -m run.compare_models                                # yolov8n / yolo11n / yolo26n -> runs/reports/model_comparison.csv
python -m run.tune_thresholds --weights runs/train/yolo26n-v1/weights/best.pt   # copy result into config.INFER
python -m run.evaluate_v1 --weights runs/train/yolo26n-v1/weights/best.pt       # frozen test set, verifies the lock
python -m run.export_edge --target pi --weights artifacts/models/champion.pt --version v1
python -m run.drift_report --recent data/field
```

Training is never started without approval from the person directing the work. See the main `README.md` for
the dataset and retraining rules.

## 5. API server

```bash
python -m run.serve --reload
```

- Health check: http://localhost:8000/health
- Interactive docs: http://localhost:8000/docs

`POST /reports` saves the photo, runs the pre-check and stores the boxes above the per-class thresholds in
`config.INFER`, with an annotated copy at `data/media/uploads/report-N-annotated.jpg`. Reports with boxes go to
`under_review`; the rest are `no_damage`.

## 6. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. Pages: `/resident` (report a defect, my reports), `/monitor` (report queue),
`/monitor/dashboard`.

The monitor **Simulator** tab embeds the standalone RDMO Unity WebGL simulator (MIT, not connected to our fleet). Fetch it once with `bash frontend/scripts/fetch-rdmo.sh` (about 187 MB into the gitignored `frontend/public/rdmo/`).

## 7. Tests and lint

```bash
cd backend && ruff check . && pytest
cd frontend && npm run lint && npm run build
```

CI (`.github/workflows/ci.yml`) runs the backend checks on every pull request. Tests force `DETECTOR=mock`, so
they need neither torch nor the weights.

## 8. Team ownership

| Owner | Files | Jira |
|---|---|---|
| Chi (data and software) | `ml/drift.py`, `app/models.py`, `app/routers/reports.py`, `app/routers/detections.py` (flag), `app/routers/monitoring.py`, `frontend/app/resident/*`, `frontend/app/monitor/page.tsx`, `monitor/reports/*`, `monitor/dashboard`, CI/CD | SCRUM-21, 23, 24, 30, 36, 37, 39, 40, 41, 44, 45 |
| Hai (model) | `ml/augment.py`, `ml/train.py`, `ml/evaluate.py`, `ml/thresholds.py`, `ml/promotion.py`, `ml/build.py`, `ml/dataset_v1.py`, `app/services/detector.py` | SCRUM-19, 25, 26, 29, 43 |
| Hoan (hardware and report) | `sim/`, `edge/`, `ml/export.py`, `app/services/flight_planner.py`, `app/services/dispatcher.py`, `app/routers/flight_plans.py`, `app/routers/missions.py`, `frontend/app/monitor/flight-plans/*` | SCRUM-20, 22, 27, 31, 33, 35, 42 |

## 9. Workflow

- One branch per Jira issue, named after its key: `git checkout -b SCRUM-24`.
- `main` is protected: open a pull request, get one review, CI must pass.
- When you add a config value, add it to `config.py` (and to `backend/.env.example` if it comes from env).
- When you change an API schema, update `backend/app/schemas.py` and `frontend/lib/types.ts` together.
