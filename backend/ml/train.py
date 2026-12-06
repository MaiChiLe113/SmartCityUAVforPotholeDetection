"""Training wrapper (§3.1d). Metrics and weights are kept in the Ultralytics run folder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TrainResult:
    model_name: str
    best_weights: Path
    metrics: dict[str, float]  # mAP50-95, mAP50, per-class AP on val


def train_one(model: Any, train_args: dict) -> TrainResult:
    """Train one Ultralytics YOLO model with `model.train(**train_args)`."""
    results = model.train(**train_args)
    metrics = {"mAP50-95": float(results.box.map), "mAP50": float(results.box.map50)}
    for class_index, ap in zip(results.ap_class_index, results.box.ap, strict=True):
        metrics[f"AP50-95/{results.names[int(class_index)]}"] = float(ap)
    return TrainResult(
        model_name=Path(str(model.ckpt_path)).name,
        best_weights=Path(model.trainer.best),
        metrics=metrics,
    )


def compare(results: list[TrainResult], out_csv: Path) -> Path:
    """Write the model comparison table (val mAP50-95, mAP50, per-class AP, best weights) to CSV."""
    import csv

    metric_names = sorted({k for r in results for k in r.metrics}, key=lambda k: (k.startswith("AP"), k))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *metric_names, "best_weights"])
        for r in results:
            writer.writerow([r.model_name, *(r.metrics.get(k, "") for k in metric_names), str(r.best_weights)])
    return out_csv
