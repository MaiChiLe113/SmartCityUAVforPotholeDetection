# Smart City UAV for Pothole Detection

COS40007 Artificial Intelligence Engineering — Group 1 (Le Mai Chi, Hoang Huu Hoan, Tran Minh Hai).

An end-to-end road-damage detection and autonomous UAV inspection system combining:

- **ML & MLOps pipeline** (`backend/ml`, `backend/run`, DVC + GitHub Actions): leakage-free Dataset v1 builder, YOLO26n training, per-class threshold tuning, drift monitoring, and human-gated automated retraining.
- **UAV inspection application** (`backend/app`, `backend/sim`, `backend/edge`, `frontend/`): FastAPI + SQLite API, real YOLO26n v1 resident-upload pre-check, multi-UAV District 1 fleet simulator with autonomous dispatch (**SSD + EE + GW**), optional live **Raspberry Pi 3 Model B V1.2** shared HTTP edge gateway, and a Next.js 15 resident/monitor dashboard with map & dispatch replay views.

**Detected classes:** `D00` longitudinal crack, `D10` transverse crack, `D20` alligator crack, `D40` pothole.

> **Real vs. simulated:** Resident upload pre-checks run the real **YOLO26n v1** weights (or `DETECTOR=mock` in lightweight/CI mode), and the shared edge gateway supports live LAN hardware-in-the-loop (HIL) inference on a physical **Raspberry Pi 3 Model B V1.2** running NCNN. The UAV fleet, flight kinematics, battery drain, weather, and fallback edge results (when `PI_WORKER_URL` is unset/unreachable) are simulated.

## Contents

- [System Architecture](#system-architecture)
- [Quick Start](#quick-start)
- [Application Walkthrough, Routes & API](#application-walkthrough-routes--api)
- [Dataset v1 & YOLO26n v1 Model](#dataset-v1--yolo26n-v1-model)
- [Fleet Simulation, Autonomous Dispatch & Pi Edge Gateway](#fleet-simulation-autonomous-dispatch--pi-edge-gateway)
- [Automated Retraining & Monitoring](#automated-retraining--monitoring)
- [Testing, CI & Contributing](#testing-ci--contributing)

---

## System Architecture

```mermaid
flowchart LR
  Res["Resident UI (Next.js 15)"] -->|"Photo + GPS Pin"| API["FastAPI Backend + SQLite"]
  API -->|"YOLO26n v1 Pre-check"| Det["Upload Detector (detector.py)"]
  Mon["Monitor Dashboard (Fleet, Map, Replay)"] <-->|"X-Role: monitor"| API
  API -->|"SSD + EE + GW Dispatcher"| Sim["Fleet & Energy Sim (3x Mavic 3E)"]
  Sim -->|"Survey Orbit Frames (LAN / Mock)"| Pi["Shared Edge Gateway (Pi 3B NCNN)"]
  Pi -->|"Detections + Temp + Queue Wait"| API
  DVC["DVC + DagsHub Data"] -->|"dvc repro (GPU Runner)"| ML["Training, Drift & Promotion"]
  ML -->|"Approved champion.pt"| Det
  ML -->|"NCNN 320 / 640 Export"| Pi
```

### Repository layout

```text
backend/                         Python 3.11: ML pipeline, FastAPI server, simulator, Pi edge gateway
  config.py                      Single source of truth for all changeable values (paths, ML, fleet, API)
  params.yaml                    DVC-tracked retraining knobs (epochs, batch, val_share, CPU demo sizes)
  dvc.yaml                       Retraining DAG: ingest -> monitor -> train -> evaluate
  environment-retrain.yml        Pinned conda environment for the GPU retraining runner
  ml/                            Core ML logic: dataset v1, grouping, training, eval, drift, ingest, promotion
  run/                           Thin CLI entry points (`python -m run.<name>`) wiring `ml/`, `app/`, `edge/`
  app/                           FastAPI API (`routers/`, `services/`, `models.py`, `schemas.py`, `mock_seed.py`)
  sim/                           Distance/energy flight model (`energy.py`), mock flight, urban map arrivals
  edge/                          Shared Raspberry Pi HTTP worker (`worker.py`), thermal model, benchmark
  artifacts/                     Champion weights pointer (`champion.pt.dvc`), metadata, metrics, decision JSON
  data/                          DVC-tracked datasets, new labelled batches (`new/batch_NNN.dvc`), SQLite DB
  monitoring/                    Drift reference (`reference.dvc`), reports, alerts, logs
  tests/                         Unit & API tests (run in CI with `.[dev]` only, no torch/ultralytics)
frontend/                        Next.js 15 (App Router, TypeScript, Tailwind CSS, Leaflet + MapLibre GL)
  lib/config.ts                  All changeable frontend settings (API URL, polling, map, upload limits)
  lib/api.ts                     Typed client (one function per backend endpoint)
  lib/types.ts                   Mirrors `backend/app/schemas.py`
  app/                           `/resident/*`, `/monitor`, `/monitor/reports/[id]`, `/monitor/flight-plans/[id]`, `/monitor/dashboard/*`
.github/workflows/
  ci.yml                         `ruff check .` and `pytest` on every PR and push to `main`
  retrain.yml                    Automated monitoring, GPU/CPU retraining, and human-gated promotion PR
```

**Design rule:** Changeable values live in `backend/config.py` (or `frontend/lib/config.ts`), logic lives in `ml/`, `app/`, `sim/`, and `edge/`, and `run/` scripts only wire them together. Machine-specific settings and secrets live in `.env` files and `.dvc/config.local`—never in git. Heavy ML imports stay inside functions in `backend/ml/` so CI runs with `.[dev]` alone.

<details>
<summary>Key Architectural Decisions (ADRs)</summary>

| Decision | Choice | Rationale & Tradeoff |
|---|---|---|
| **App stack** | FastAPI + SQLite monolith, Next.js 15 typed client | Right-sized for demo scale with one backend process; `DATABASE_URL` allows switching to PostgreSQL later if multi-process writes are needed. |
| **ADR-002 (Weights init)** | COCO-pretrained (`yolo26n.pt`) or current champion only | Prevents data contamination from third-party road-damage checkpoints or earlier leaky prototype weights. |
| **ADR-003 (Optimizer)** | Pin `MuSGD` (`lr0=0.01`, `momentum=0.9`) | Ultralytics `optimizer="auto"` ignores `lr0` and switches between AdamW and MuSGD by iteration count, making smoke runs inconsistent with full runs. |
| **ADR-007 (Dataset v1)** | Grouped 70/15/15 split + sha256-locked frozen test set | Replaced the leaky published split (where 1,159 of 1,243 aerial val images shared siblings in train); guarantees honest, non-leaky evaluation. |
| **Edge deployment** | Shared Raspberry Pi 3 Model B V1.2 ground-station gateway | DJI Mavic 3 Enterprise cannot carry a Pi payload and has no onboard accelerator; placing one Pi at the ground station matches the real downlink and exposes real thermal/queue contention across the 3-UAV fleet. |

</details>

---

## Quick Start

### 1. Prerequisites

- **Python 3.11+**, **Node.js 20+**, **git**
- **NVIDIA GPU + CUDA** for training (the API upload pre-check also runs on CPU, or without PyTorch using `DETECTOR=mock`)

### 2. Backend setup & champion weights

```bash
cd backend
pip install -e ".[dev,ml,dvc]"      # or `pip install -e ".[dev]"` if using DETECTOR=mock
cp .env.example .env                # configure DETECTOR / DEVICE if needed
```

Datasets and weights are versioned with DVC on DagsHub (`0ceanya/pothole-uav-data`), not git. Configure your DagsHub token once from the repository root and pull the champion model (or full dataset):

```bash
dvc remote modify origin --local access_key_id <DagsHub-token>
dvc remote modify origin --local secret_access_key <DagsHub-token>
dvc pull backend/artifacts/models/champion.pt.dvc   # minimum needed for the API pre-check
# or `dvc pull` to download the full dataset (~9 GB)
```

Start the FastAPI backend (from `backend/`):

```bash
python -m run.serve --reload
```

- Health check: `http://localhost:8000/health`
- Interactive OpenAPI docs: `http://localhost:8000/docs`

On first start with an empty SQLite database, `app/mock_seed.py` seeds sample District 1 reports so the UI is immediately populated.

### 3. Frontend setup

```bash
cd frontend
cp .env.local.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`.

### 4. Environment variables

| File | Variable | Default | Meaning |
|---|---|---|---|
| `backend/.env` | `DATABASE_URL` | `sqlite:///./data/app.db` | SQLAlchemy database URL |
| | `DEVICE` | `0` | Training device (`0`, `0,1`, `cpu`, `mps`) |
| | `CORS_ORIGINS` | `http://localhost:3000,...` | Comma-separated origins allowed by FastAPI CORS |
| | `MEDIA_DIR` | `./data/media` | Storage directory for uploaded & annotated photos |
| | `DETECTOR` | `yolo` | Upload pre-check backend: `yolo` (real model) or `mock` (hash-based fake boxes) |
| | `SERVER_WEIGHTS` | *(empty)* | Override weights path; empty uses `artifacts/models/champion.pt`, falling back to `runs/train/yolo26n-v1/weights/best.pt` |
| | `SERVER_DEVICE` | *(empty)* | Pre-check device; empty lets Ultralytics pick GPU if available, else `cpu` |
| | `SIM_TIME_SCALE` | `15` | Simulated seconds per wall second (`1` for real-time / tests) |
| | `AUTO_TICK` | `1` | Background autonomous dispatch loop (`0` disables in tests) |
| | `SIM_WEATHER` | `1` | Simulated wind/storm/rain safety cycle (`0` forces calm weather) |
| | `PI_WORKER_URL` | *(empty)* | Shared Pi HTTP edge worker URL (e.g. `http://192.168.1.50:7232`); empty uses measured-latency mock fallback |
| | `HIL_ORBIT_SITES_DIR` | *(empty)* | Optional recorded multi-view aerial site folder for live HIL orbits; empty reuses the report photo |
| `frontend/.env.local` | `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend API base URL |

---

## Application Walkthrough, Routes & API

### End-to-end flow

1. **Resident submission (`/resident/report`):** Resident pins a location and uploads a road photo (`POST /reports`). The backend saves the image, runs the YOLO26n v1 pre-check against per-class thresholds in `config.INFER`, writes an annotated copy (`data/media/uploads/report-N-annotated.jpg`), and sets status to `under_review` (if boxes found) or `no_damage`.
2. **Monitor review (`/monitor`, `/monitor/reports/[id]`):** A UAV monitor inspects the photo + pre-check boxes and confirms or rejects the report (`PATCH /reports/{id}/review`).
3. **Autonomous fleet dispatch (`/monitor/dashboard`):** Confirmed reports enter the district inspection queue (reports within `15 m` merge into an open task). The background dispatcher checks weather/safety gates, evaluates fleet bids, approves a flight plan, and launches a simulated UAV (`uav_dispatched`). Monitors can also manually approve/reject plans (`/monitor/flight-plans/[id]`), cancel queued tasks, or recall flying drones.
4. **Flight & Pi edge verification (`/monitor/dashboard?mission=ID`, `/monitor/dashboard/map`):** As the UAV flies and orbits the target, survey frames are sent to the shared Raspberry Pi edge gateway (or mock fallback). Confirmed damage updates the report to `confirmed` (otherwise `not_confirmed`).
5. **History & Dispatch Replay (`/monitor/dashboard/history`, `/monitor/dashboard/replay`):** Inspect completed missions, telemetry, decision logs, and interactive District 1 dispatch replays (`frontend/public/replays/district-1-dispatch.json`).

**Demo role guard:** Control endpoints require header `X-Role: monitor` (`backend/app/routers/auth.py`). This is a demo-grade role separator (not production authentication); the frontend role switcher sets it automatically.

**Report statuses:** `submitted` → `no_damage` | `under_review` → `rejected` | `uav_dispatched` → `confirmed` | `not_confirmed`.

### Frontend routes

| Role | Route | Purpose |
|---|---|---|
| Shared | `/` | Role selector / landing page |
| Resident | `/resident`, `/resident/home` | Resident home & report status overview |
| Resident | `/resident/report` | Pin location on map, upload photo, view live YOLO pre-check |
| Resident | `/resident/reports`, `/resident/reports/[id]` | Track submitted reports and UAV verification status |
| Resident | `/resident/photos` | Uploaded photo history |
| Monitor | `/monitor` | Incoming report queue & map |
| Monitor | `/monitor/reports/[id]` | Review report, flag false detections, confirm/reject |
| Monitor | `/monitor/flight-plans/[id]` | Inspect route/energy estimate, approve/reject/request changes |
| Monitor | `/monitor/dashboard` | Fleet overview (3 UAV cards, weather/safety status, queue) or live mission view (`?mission=ID`) |
| Monitor | `/monitor/dashboard/map`, `/monitor/dashboard/map/[droneId]` | Live district fleet map and per-drone view |
| Monitor | `/monitor/dashboard/history` | Past missions & telemetry history |
| Monitor | `/monitor/dashboard/replay` | Interactive District 1 dispatch & Digital Twin replay |

<details>
<summary>REST API Endpoint Reference</summary>

| Group | Method & Path | Role | Purpose |
|---|---|---|---|
| **Health** | `GET /health` | Public | Liveness check |
| **Reports** | `POST /reports` | Public | Upload photo + coordinates, run YOLO pre-check |
| | `GET /reports`, `GET /reports/{id}` | Public | List / fetch reports |
| | `PATCH /reports/{id}/review` | Monitor | Confirm or reject a report under review |
| **Detections** | `GET /reports/{id}/detections` | Public | List detections on a report |
| | `POST /detections/{id}/flag` | Monitor | Flag a false-positive detection |
| **Flight Plans & Queue** | `POST /reports/{id}/flight-plan` | Monitor | Propose a flight plan for a report |
| | `GET /reports/{id}/flight-plans`, `GET /flight-plans/{id}` | Public | List / fetch flight plans |
| | `POST /flight-plans/{id}/{approve,reject,request-changes}` | Monitor | Manual flight plan decision |
| | `POST /reports/{id}/{enqueue,cancel}` | Monitor | Enqueue or cancel a dispatch task |
| | `POST /dispatcher/tick` | Monitor | Trigger one autonomous dispatch cycle |
| **Missions & Camera** | `GET /missions`, `GET /missions/{id}` | Public | List / fetch missions |
| | `POST /missions/{id}/{dispatch,recall}` | Monitor | Manually launch or recall a mission |
| | `POST /missions/{id}/telemetry`, `GET /missions/{id}/telemetry/latest` | Public | Post / read mission telemetry |
| | `POST /missions/{id}/results`, `GET /missions/{id}/detections` | Public | Submit edge results / list mission detections |
| | `POST /missions/{id}/camera/request`, `GET .../camera`, `POST .../camera/stop` | Monitor/Public | Request, view, or stop live camera session |
| **Fleet** | `GET /fleet` | Public | Live 3-UAV state, queue, weather, safety decisions |
| **Telemetry** | `POST /telemetry/ingest` | Public | Ingest DJI-format telemetry sample |
| **Monitoring** | `GET /monitoring/metrics`, `GET /monitoring/drift-report` | Public | Model/data metrics and latest drift report |
| **Dev** | `POST /dev/reset` | Monitor | Reset demo SQLite DB to seed state |

</details>

---

## Dataset v1 & YOLO26n v1 Model

Dataset v1 (`backend/data/interim_v1/`, built & frozen 2026-11-23) replaced an earlier leaky prototype split. It enforces a grouped **70 / 15 / 15** train / validation / frozen-test split where exact copies, flips, multi-tile UAV frames, and confirmed near-duplicates always stay on the same side. The test set is locked by sha256 (`3fe092f3d4570ba176d10f829ac6a6173162b2ae91a8fd125edd1df67efa1ef7` in `backend/data/interim_v1/test_lock.json`).

### Champion model (`yolo26n-v1`) headline metrics

Trained from COCO-pretrained `yolo26n.pt` for 100 epochs at 640 px (`MuSGD`, `lr0=0.01`, `batch=32`, seed `42`):

| Split | Images | Ground | Aerial | Negatives | mAP50 | mAP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 21,052 | 15,304 | 5,748 | 0 | — | — | — | — |
| Validation | 3,982 | 3,271 | 711 | 243 | 0.603 | 0.303 | — | — |
| **Test (frozen, FP32)** | **4,039** | **3,270** | **769** | **247** | **0.607** | **0.309** | **0.671** | **0.559** |

- **Per-class frozen test AP50 / AP50-95:** `D00` 0.568 / 0.304 · `D10` 0.541 / 0.259 · `D20` 0.663 / 0.354 · `D40` 0.656 / 0.319.
- **Tuned per-class confidence thresholds** (validation F1-optimal in `config.INFER.conf_thresholds`; YOLO26 is `end2end` NMS-free): `D00: 0.232`, `D10: 0.233`, `D20: 0.287`, `D40: 0.267`.

### Common ML commands

Run from `backend/`:

```bash
python -m run.build_dataset_v1 build                                             # dry-run rebuild of v1 split lists
python -m run.train --model yolo26n.pt --smoke                                   # quick 3-epoch smoke test on 5% subset
python -m run.train --model yolo26n.pt --data data/interim_v1/data.yaml --name yolo26n-v1
python -m run.compare_models                                                     # yolov8n / yolo11n / yolo26n comparison CSV
python -m run.tune_thresholds --weights runs/train/yolo26n-v1/weights/best.pt    # tune per-class thresholds on val only
python -m run.evaluate_v1 --weights runs/train/yolo26n-v1/weights/best.pt        # verifies frozen test lock first
python -m run.export_edge --target pi --weights artifacts/models/champion.pt --version v1
python -m run.drift_report --recent data/field
```

**Pipeline rules:**

- Select checkpoints and tune confidence thresholds on **validation only**. Score the frozen test set once per model after verifying `test_lock.json`.
- Always initialize training from COCO-pretrained weights or the current `champion.pt`—never from prototype runs or third-party road-damage checkpoints.
- Never commit raw datasets, `.pt`/NCNN weights, or `runs/` outputs to git.

<details>
<summary>Dataset v1 Details: Sources, Class Mapping, Grouping Rules & Known Limits</summary>

#### Sources & citations

| Source | Record / Version | Licence | Included | Excluded |
|---|---|---|---|---|
| **Unified Road Defect Dataset** | HF `TamAko783/Unified_Road_Defect_Dataset` (`7ba2309c...`) | Mixed (see upstream) | RDD2022 ground, RDD2022 `China_Drone`, RoadDamageVision (RDV) | Its `uav_*` files (replaced by original UAV-PDD2023) |
| **RDD2022 China_Drone** | Figshare `21431547` (`China_Drone.zip`) | CC BY 4.0 | 482 images dropped by unified set (5 clean, 477 repair/block-crack hard negatives) | Remaining 1,919 (already in unified set) |
| **UAV-PDD2023** | Zenodo `8429208` (`UAV-PDD2023.zip`, md5 `0745d017...`) | CC BY 4.0 | All 2,440 tiles (2592×1944, 30 m) | Oblique crack (1,686 boxes) and Repair (282 boxes) |
| **HighRPD** | Mendeley `sywswj7djj` v1 (`HighRPD.zip`) | CC BY 4.0 | 1,412 pothole boxes in 997/11,696 tiles as **external test only** | Line/block cracks (incompatible taxonomy); never used in train |

*Citations:* RDD2022 (Arya et al., 2022), UAV-PDD2023 (Yan & Zhang, *Data in Brief* 2023), RoadDamageVision (Silva Zendron & Leithardt, Mendeley Data), HighRPD (He et al., *Data in Brief* 2025).

#### Class mapping

| Target class | RDD2022 / RDV | UAV-PDD2023 | HighRPD (external test) |
|---|---|---|---|
| `0` D00 longitudinal crack | D00 | Longitudinal crack | — |
| `1` D10 transverse crack | D10 | Transverse crack | — |
| `2` D20 alligator crack | D20 | Alligator crack | — |
| `3` D40 pothole | D40 | Pothole | Pothole (id 2) |
| *Dropped* | D43, D44, D50, Repair, Block crack | Oblique crack, Repair | Line crack, Block crack |

Clean images (zero raw boxes) and hard negatives (only dropped classes, e.g. repair patches) are kept in validation/test only in Dataset v1.

#### Leakage-free union-find grouping

30,738 source images were clustered into 24,608 groups before splitting (seed `42`, stratified by source & rarest class):
1. **Filename links:** RDD `China_Drone` photos linked to RDV re-exports; RDV exports sharing a base name.
2. **Exact bytes:** identical `sha256`.
3. **UAV-PDD frame:** all 12 files per frame (3 flips `lr_`/`tb_`/`r180_` × 4 tiles).
4. **Near-duplicates:** 64-bit dHash ≤ 6 bits across 8 flip/rotation poses, confirmed by 64×64 mean absolute grey difference ≤ 5.0 (≤ 2.0 deduplicated so val/test scores each photo once; 2.0–5.0 kept on the same split side). 1,625 extra val/test copies and 40 negatives in train groups were excluded.

#### Known limits

- **Aerial scarcity:** ~3,000 distinct aerial units (1,919 China_Drone, 492 RDV bases, 237 UAV-PDD frames); test contains only 69 aerial D20 boxes and 14 UAV-PDD D40 boxes.
- **Clean-road coverage:** Most test negatives are repair-patch hard negatives (only 3 clean aerial test images).
- **Domain gap:** No Vietnamese roads, night, or rain imagery; 121 consecutive dashcam pairs sit just outside the 5.0 pixel-diff threshold (5.0–7.0).

#### Rebuild commands (from `backend/`)

```bash
python -m run.build_dataset_v1 prepare
python -m run.build_dataset_v1 calibrate
python -m run.build_dataset_v1 build        # dry run; `freeze` writes test_lock.json once
```

</details>

<details>
<summary>YOLO26n v1 Training Recipe & Full Frozen Test Breakdown</summary>

#### Environment & recipe

- **Hardware:** RTX 3060 12 GB (~6 GB VRAM peak), i7-12700K, 31.8 GB RAM, Windows 11, Python 3.11.15, PyTorch `2.14.1+cu126`, Ultralytics `8.4.184`.
- **Schedule:** 100 epochs (4 h 56 min, patience 20, best at epoch 100; validation flattened after ~epoch 80), `batch=32`, `imgsz=640`, AMP, 4 workers, `seed=42`, `MuSGD` (`lr0=0.01`, `lrf=0.01`, `momentum=0.9`, `weight_decay=0.0005`), `mosaic=1.0` (off last 10 epochs), `fliplr=0.5`, `degrees=5`, `scale=0.5`.

#### Subset test results (FP32, scored once)

| Subset | Images | mAP50 | mAP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| All | 4,039 | 0.607 | 0.309 | 0.671 | 0.559 |
| Ground | 3,270 | 0.578 | 0.289 | 0.640 | 0.528 |
| Aerial (all) | 769 | 0.551 | 0.282 | 0.638 | 0.574 |
| RDV (aerial close-ups) | 75 | 0.589 | 0.301 | 0.703 | 0.594 |
| UAV-PDD (30 m drone tiles) | 124 | 0.207 | 0.062 | 0.359 | 0.241 |
| External HighRPD (D40 only) | 11,696 tiles | 0.090 | — | — | 0.080 |

#### Key findings

1. **True 30 m drone imagery is the main bottleneck:** Aerial headline mAP50 (0.551) is dominated by China_Drone (570 images) and RDV close-ups; UAV-PDD scores 0.207 (pothole AP 0.001 on 14 boxes) and external HighRPD D40 AP50 is 0.090.
2. **Hard negatives:** 23% of the 244 repair-patch test images trigger at least one detection at tuned thresholds (expected with zero negatives in v1 training; clean-road batches are added via retraining).
3. **Priority improvements:** Collect/tile 30 m drone potholes, evaluate on 640 px crops of 1080p frames, add clean/hard negatives up to ~10% of training, and assemble ≥150 clean aerial road images for false-alarm benchmarking.

</details>

---

## Fleet Simulation, Autonomous Dispatch & Pi Edge Gateway

### Fleet & energy model (`backend/sim/`, `backend/app/services/`)

- **Service area:** District 1, Ho Chi Minh City — 2 km radius around `(10.7769, 106.7009)`, 1 base, 3 simulated UAVs (`sim-uav-1`..`sim-uav-3`).
- **Reference airframe (DJI Mavic 3 Enterprise):** 1.05 kg, 77 Wh battery; cruise `9 m/s` (`2.22%/min`), survey/hover/climb/descent (`2.63%/min`, survey `5 m/s`, climb/descent `3 m/s`), `1.25×` conservative safety factor, `25%` minimum return-to-home (RTH) reserve, `120 s` base battery swap when landing below `60%`.
- **Safety gate (`SafetyConfig`):** Blocks launches when mean wind > `8 m/s`, gusts > `12 m/s`, rain is active, or battery < `30%`; recalls active flights above launch wind + `2 m/s` hysteresis. Priority order: `D40` (3) > `D20` (2) > `D10`/`D00` (1).
- **Autonomous dispatch (`SSD` + `EE` + `GW`):**
  - **Allocators:** `baseline` (FIFO nearest feasible), `auction` (lowest-arrival-time bid across busy and idle drones), and `insertion` / **SSD** (single-stop diversion & multi-stop plans up to 3 stops within `400 m`, chaining missions from air without returning to base until reserve requires it).
  - **Early Exit (`EE`):** Survey orbit stops early on the GCS once `early_exit_min_hits` strong detections confirm damage, escalating ambiguous `320 px` frames to `640 px`.
  - **Gateway Governor (`GW`):** Dynamically adapts `320/640 px` resolution and `4/2` CPU threads per frame using the Pi's reported temperature and FIFO queue depth.

### Shared Raspberry Pi 3 Model B V1.2 edge gateway (`backend/edge/worker.py`)

All drones share one FIFO HTTP edge worker (`EDGE_WORKER.shared_gateway = True`) running NCNN CPU inference on a Raspberry Pi 3 Model B V1.2 (BCM2837 1.2 GHz quad Cortex-A53, 1 GB RAM, 64-bit Pi OS Lite). At mission launch, the GCS reads `/health` from the Pi and runs `GatewayQueueSimulator` to forecast survey dwell and battery; if `PI_WORKER_URL` is unset or unreachable, the backend logs and falls back to the measured-latency mock edge model.

Start the worker on the Raspberry Pi:

```bash
cd backend
python -m edge.worker --package-320 weights/pi_320_ncnn --package-640 weights/pi_640_ncnn \
  --host 0.0.0.0 --port 7232 --prefer-ncnn --strict-classes
```

Then point the backend at it via `PI_WORKER_URL=http://<pi-lan-ip>:7232` in `backend/.env`.

<details>
<summary>Offline Benchmarks, Live HIL & Digital Twin Replay Commands</summary>

Run from `backend/`:

```bash
# Compare baseline vs auction allocators & scale-out (3, 5, 10 drones)
python -m run.scenarios --seeds 42 43 44 --burst-reports 10 --drones 3 5 10

# Full 30-seed paper evaluation campaign (workloads, ablations, MILP gap, sensitivity sweeps)
python -m run.paper_experiments

# Live LAN Hardware-in-the-Loop (HIL) validation against physical Raspberry Pi 3B
python -m run.live_hil_experiment --help

# Evaluate trained/exported 320 & 640 NCNN accuracy & calibrate VisionCalibration
python -m run.eval_edge_accuracy --help

# Generate 300 DPI IEEE figures from runs/paper/ artifacts
python -m run.plot_paper_figures

# Regenerate or verify the frontend District 1 dispatch replay fixture
python -m run.export_dispatch_replay
```

</details>

---

## Automated Retraining & Monitoring

`.github/workflows/retrain.yml` monitors incoming labelled data batches and retrains the model automatically on:

- **Push to `main`** touching `backend/data/new/*.dvc` or `backend/params.yaml`
- **Weekly schedule** (Mondays 01:00 UTC+7 — monitors every week; retrains only when new untrained batches exist)
- **Manual dispatch** (`workflow_dispatch`, supporting `mode=gpu|cpu`, `smoke`, and `force`)

```text
git push (batch_NNN.dvc) ─┐
weekly schedule ──────────┼─> check (hosted) ──> retrain-gpu (self-hosted gpu) ──> promote (model-approval) ──> PR
manual run ───────────────┘     │                  or retrain-cpu (hosted demo)
                                ├─ detects untrained batches
                                ├─ writes drift & data-quality report (opens issue on drift alert)
                                └─ evaluates trigger decision
```

### Enforced pipeline guardrails

- **Leakage prevention (`ml/ingest.py`):** Rejects any incoming image that is a byte copy or confirmed near-duplicate (dHash ≤ 6 bits + pixel diff ≤ 5.0 across 8 poses) of any Dataset v1 validation or test image.
- **Stable group splitting:** Near-duplicate incoming images are grouped and assigned 85% train / 15% validation by stable hash so earlier splits never shift as new batches arrive.
- **Validation-only promotion gate (`ml/promotion.py`):** Warm-starts from `champion.pt` (`params.yaml`: 20 epochs, `batch=32`). Challenger promotes only if it beats the champion on validation `mAP50-95`, does not regress aerial `mAP50-95`, and loses no more than `0.01` `AP50-95` on any class. The frozen test lock is verified before and after scoring. *Note:* warm-starting with the from-scratch `lr0=0.01` schedule typically keeps the existing champion—this is the gate working as designed.
- **Human approval:** Promotion requires approval in the GitHub `model-approval` environment and arrives as a PR (hosted `retrain-cpu` demo runs never promote).

### Adding a new data batch

Images and YOLO labels must use classes `0=D00, 1=D10, 2=D20, 3=D40` (empty `.txt` = clean road). Always run `dvc push` **before** `git push`:

```bash
cd backend
# Build batches from an RDD2022 zip, or place images/ and labels/ under data/new/batch_NNN/
python -m run.prepare_batches --zip data/raw/rdd2022_czech/Czech.zip --country Czech --batches 5

dvc add data/new/batch_003
dvc push data/new/batch_003.dvc
git switch -c data/batch-003
git add data/new/batch_003.dvc data/new/.gitignore
git commit -m "feat(data): add batch 003"
git push -u origin data/batch-003
```

### Running the DVC pipeline locally

```bash
cd backend
python -m run.ingest_batches --check-only   # list pending batches
dvc repro                                   # ingest -> monitor -> train (GPU) -> evaluate
dvc metrics show                            # inspect drift & evaluation metrics
dvc dag                                     # show pipeline DAG
```

<details>
<summary>DagsHub Admin Settings, Self-Hosted GPU Runner Setup (hai-rtx3060) & Troubleshooting</summary>

#### GitHub repository settings

| Setting | Location | Value |
|---|---|---|
| Secret `DAGSHUB_TOKEN` | Settings → Secrets and variables → Actions → Secrets | DagsHub token with write access to `0ceanya/pothole-uav-data` |
| Variable `RETRAIN_MODE` | Settings → Secrets and variables → Actions → Variables | `gpu` when a self-hosted GPU runner is online, otherwise `cpu` |
| Environment `model-approval` | Settings → Environments | Required reviewers permitted to approve model promotion |
| Workflow permissions | Settings → Actions → General | Read/write permissions + allow Actions to create/approve PRs |
| Fork PRs | Settings → Actions → General | Require approval for all external contributors |

#### Hosting the self-hosted `gpu` runner on any PC

**Requirements:** NVIDIA GPU ≥ 8 GB VRAM (~6 GB at `batch=32`; lower `batch` in `params.yaml` for smaller cards), Windows 10/11 or Linux, Git (Git Bash on Windows), Miniconda/Anaconda, ~25 GB free disk.

1. **Create environment & verify CUDA:**
   ```bash
   conda env create -f backend/environment-retrain.yml
   conda activate pothole-retrain
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
2. **Pre-populate shared DVC cache (same drive as the runner folder so jobs hard-link ~9 GB instead of copying):**
   ```bash
   dvc cache dir --global C:/dvc-cache          # ~/dvc-cache on Linux
   dvc remote modify origin --local access_key_id <DagsHub-token>
   dvc remote modify origin --local secret_access_key <DagsHub-token>
   dvc pull --allow-missing
   cd backend && python -m run.check_env        # must print READY
   ```
3. **Register runner** (from Settings → Actions → Runners → New self-hosted runner):
   ```bash
   ./config.cmd --url https://github.com/MaiChiLe113/SmartCityUAVforPotholeDetection \
     --token <TOKEN> --labels gpu --name <your-pc> --unattended
   ```
4. **Create `.env` inside the runner folder** (next to `run.cmd` / `run.sh`):
   ```env
   RETRAIN_PY=C:\Users\<you>\miniconda3\envs\pothole-retrain\python.exe
   DVC_CACHE_DIR=C:/dvc-cache
   ```
5. **Start runner:** On Linux run `./run.sh`. On Windows create `start-runner.cmd` so Git Bash precedes WSL `bash.exe`:
   ```bat
   @echo off
   set "PATH=C:\Program Files\Git\bin;%PATH%"
   call "%~dp0run.cmd"
   ```
   Verify with **Actions → Retrain on New Data → Run workflow → `mode=gpu`, `smoke` ✓** (~20 min, 1 epoch, never promotes).

#### Current team runner (`hai-rtx3060`)

- **Specs:** Windows 11, RTX 3060 12 GB, `C:\actions-runner`, shared cache `C:/dvc-cache`, labels `self-hosted, Windows, X64, gpu`, `RETRAIN_MODE=gpu`.
- **Measured runtimes:** `dvc pull` ~3 min, training ~3.6 min/epoch, val+test eval ~11 min → **1-epoch smoke ~20 min**, **20-epoch full retrain ~90 min**.
- **Always-on setup:** Launched at user logon via `schtasks` (not as a Windows Service, which cannot access user conda envs) with AC sleep/hibernate disabled (`powercfg`). Keep ~15 GB free on `C:`. Set `RETRAIN_MODE=cpu` during prolonged downtime.
- **Public repo security:** GPU jobs never run on `pull_request` events, run under a non-admin user account, and require approval for external contributors.

#### Troubleshooting

| Symptom | Cause & fix |
|---|---|
| `retrain-gpu` stays Queued | No `gpu` runner is online; start the runner or switch `RETRAIN_MODE=cpu`. |
| `dvc pull` fails with 401/403 | Missing or expired `DAGSHUB_TOKEN` secret or local DVC remote token. |
| `dvc pull` reports missing files | `git push` happened before `dvc push`; push data from the authoring machine. |
| DagsHub push fails on size | Free storage quota exceeded on `0ceanya/pothole-uav-data`. |
| `check_env` prints `NOT READY` | Inspect `FAIL` lines (versions, CUDA, missing data, or modified test lock). |
| Frozen test lock fails | Test images/labels changed; restore with `dvc checkout data/prototype/images data/prototype/labels`. |
| `promote` did not run | Challenger did not pass validation gates (expected under default warm-start `lr0`); inspect `decision.json` artifact. |
| `PermissionError ... labels.cache` | Stale read-only Ultralytics cache inside `_work/.../backend/data`; delete leftover `*.cache` files. |
| Promotion PR has no CI checks | PRs created with `GITHUB_TOKEN` do not trigger workflows; close and reopen the PR (or push an empty commit). |

</details>

---

## Testing, CI & Contributing

### Lint & test commands

```bash
# Backend (runs in GitHub Actions CI; forces DETECTOR=mock, no torch/ultralytics required)
cd backend
ruff check .
pytest

# Frontend
cd frontend
npm run lint
npm run build
```

### Workflow & conventions

- Use one branch per change and Conventional Commit messages (`feat(scope): ...`, `fix:`, `ci:`, `docs:`).
- Merge into `main` through a pull request with passing CI checks.
- Put new config constants in `backend/config.py` (and `backend/.env.example` if read from env).
- Whenever an API schema changes, update `backend/app/schemas.py` and `frontend/lib/types.ts` together.

### Team ownership

| Member | Areas |
|---|---|
| **Le Mai Chi** | Data & software: `ml/drift.py`, `app/models.py`, `app/routers/{reports,detections,monitoring}.py`, `frontend/app/resident/*`, monitor queue/review/dashboard, CI/CD |
| **Tran Minh Hai** | Model & dataset: `ml/{augment,train,evaluate,thresholds,promotion,build,dataset_v1}.py`, `app/services/detector.py`, GPU retraining runner |
| **Hoang Huu Hoan** | Simulation, dispatch & edge hardware: `sim/`, `edge/`, `ml/export.py`, `app/services/{flight_planner,dispatcher,fleet,allocators,safety,paper_eval}.py`, `app/routers/{flight_plans,missions,fleet}.py`, `frontend/app/monitor/flight-plans/*` |
