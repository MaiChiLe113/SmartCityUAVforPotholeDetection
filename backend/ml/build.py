"""Build/compile layer: turns the values in config.py into objects that are ready to run.

Run scripts (run/*.py) call these functions and hold no values of their own.
Every function takes its config section as a default argument so tests can pass a different one.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from config import (
    AUGMENT,
    DATASET_V1,
    EXPORT,
    MONITOR,
    PATHS,
    RETRAIN,
    TRAIN,
    AugmentConfig,
    DatasetV1Config,
    ExportConfig,
    MonitorConfig,
    RetrainConfig,
    TrainConfig,
)
from ml.augment import to_ultralytics_hyp

if TYPE_CHECKING:
    from ml.drift import DriftMonitor
    from ml.export import Exporter


# --- Data (dataset v1, ADR-007) ----------------------------------------------
def build_data_yaml_from_disk(cfg: DatasetV1Config = DATASET_V1) -> Path:
    """The dataset v1 data.yaml written by `python -m run.build_dataset_v1 build`."""
    path = cfg.output_dir / "data.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `python -m run.build_dataset_v1 build` first")
    return path


# --- Model (SCRUM-19, SCRUM-25, Hai) ----------------------------------------
def build_model(name: str = TRAIN.baseline, cfg: TrainConfig = TRAIN) -> Any:
    """Return an `ultralytics.YOLO` model for one of cfg.candidates (pretrained weights)."""
    if name not in cfg.candidates:
        raise ValueError(f"unknown model {name!r}, expected one of {cfg.candidates}")

    from ultralytics import YOLO

    return YOLO(name)


def assert_allowed_init(weights: Path, cfg: TrainConfig = TRAIN, retrain: RetrainConfig = RETRAIN) -> Path:
    """Allow only COCO-pretrained candidates or the current champion as a starting point.

    Prototype runs and TamAko783 checkpoints saw images that are now in validation or test, so starting
    from them would leak (ADR-002).
    """
    if "tamako" in str(weights).lower():
        raise ValueError(f"{weights}: TamAko783 weights are never used to initialise training")
    if str(weights) in cfg.candidates:
        return weights
    if weights.resolve() == retrain.champion.resolve():
        return weights
    raise ValueError(f"{weights}: start from a COCO candidate {cfg.candidates} or the champion {retrain.champion}")


def build_model_from_weights(weights: Path) -> Any:
    """Return `ultralytics.YOLO` loaded from an allowed checkpoint (see assert_allowed_init)."""
    assert_allowed_init(weights)
    from ultralytics import YOLO

    return YOLO(str(weights))


def compile_train_args(
    model_name: str,
    data_yaml: Path,
    cfg: TrainConfig = TRAIN,
    aug: AugmentConfig = AUGMENT,
    smoke: bool = False,
    epochs: int | None = None,
) -> dict:
    """Merge TRAIN and AUGMENT into the kwargs for `model.train(**args)`.

    Same args for every candidate so the comparison is fair. `smoke=True` uses
    cfg.smoke_fraction / cfg.smoke_epochs for a quick local check.
    """
    args = {
        "data": str(data_yaml),
        "imgsz": cfg.imgsz,
        "epochs": epochs or (cfg.smoke_epochs if smoke else cfg.epochs),
        "patience": cfg.patience,
        "batch": cfg.batch,
        "device": cfg.device,
        "workers": cfg.workers,
        "optimizer": cfg.optimizer,
        "lr0": cfg.lr0,
        "momentum": cfg.momentum,
        "seed": cfg.seed,
        "project": str(PATHS.runs_dir / "train"),
        "name": f"{Path(model_name).stem}{'-smoke' if smoke else ''}",
        **to_ultralytics_hyp(aug),
    }
    if smoke:
        args["fraction"] = cfg.smoke_fraction
    return args


# --- Monitoring (SCRUM-36) -----------------------------------------------------
def build_drift_monitor(cfg: MonitorConfig = MONITOR) -> DriftMonitor:
    from ml.drift import DriftMonitor

    return DriftMonitor(cfg)


# --- Edge export (SCRUM-35) ----------------------------------------------------
def build_exporter(target: str, cfg: ExportConfig = EXPORT) -> Exporter:
    from ml.export import Exporter

    return Exporter(target, cfg)
