"""Server-side YOLO pre-check on resident uploads, FP32 PyTorch (§3.1 Table 3.4). Owner: Hai (SCRUM-29)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import DETECTOR, INFER, DetectorConfig, InferConfig


@dataclass
class DetectionResult:
    cls: str
    confidence: float
    box_xyxy: list[float]
    frame_id: str
    model_version: str


def resolve_weights(cfg: DetectorConfig = DETECTOR) -> Path:
    """cfg.weights if set (must exist), else the first of cfg.fallback_weights that exists."""
    if cfg.weights:
        path = Path(cfg.weights)
        if not path.is_file():
            raise FileNotFoundError(f"SERVER_WEIGHTS points to a missing file: {path}")
        return path
    for path in cfg.fallback_weights:
        if path.is_file():
            return path
    tried = ", ".join(str(p) for p in cfg.fallback_weights)
    raise FileNotFoundError(f"No server weights found; set SERVER_WEIGHTS or add one of: {tried}")


def _load_yolo(weights: Path) -> Any:
    from ultralytics import YOLO  # heavy import kept local: CI installs .[dev] only

    return YOLO(str(weights))


class Detector:
    """Loads the weights once and runs predictions with per-class thresholds from config.INFER.

    One model object is shared by every request, and Ultralytics predictors are not thread-safe,
    so predict() runs under a lock."""

    def __init__(
        self,
        weights: Path | None = None,
        cfg: InferConfig = INFER,
        det_cfg: DetectorConfig = DETECTOR,
        *,
        model_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.det_cfg = det_cfg
        self.weights = weights
        self.model: Any = None
        self.model_version: str = det_cfg.model_version
        self.deployment = f"server-{cfg.server_precision}"
        self._model_loader = model_loader or _load_yolo
        self._lock = threading.Lock()

    def load(self) -> None:
        """Load the weights (resolve_weights() when none were given) and check the class names."""
        if self.weights is None:
            self.weights = resolve_weights(self.det_cfg)
        self.model = self._model_loader(self.weights)
        unknown = set(self._names().values()) - set(self.cfg.conf_thresholds)
        if unknown:
            raise ValueError(f"{self.weights} has classes without a threshold in INFER: {sorted(unknown)}")

    def _names(self) -> dict[int, str]:
        names = self.model.names
        return dict(enumerate(names)) if isinstance(names, (list, tuple)) else dict(names)

    def predict(self, image_path: Path, frame_id: str) -> list[DetectionResult]:
        """Run detection at cfg.imgsz and keep boxes above their class's threshold, highest confidence first."""
        if self.model is None:
            self.load()
        kwargs: dict[str, Any] = {
            "imgsz": self.cfg.imgsz,
            # Ultralytics has one conf for all classes: predict at the lowest, then filter per class below.
            "conf": min(self.cfg.conf_thresholds.values()),
            "iou": self.cfg.iou,
            "max_det": self.cfg.max_det,
            "verbose": False,
        }
        if self.det_cfg.device:
            kwargs["device"] = self.det_cfg.device
        with self._lock:
            result = self.model.predict(str(image_path), **kwargs)[0]
        names = self._names()
        boxes = result.boxes
        out = []
        for cls_id, conf, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True):
            cls = names[int(cls_id)]
            if conf < self.cfg.conf_thresholds[cls]:
                continue
            out.append(
                DetectionResult(
                    cls=cls,
                    confidence=round(float(conf), 3),
                    box_xyxy=[round(float(v), 1) for v in xyxy],
                    frame_id=frame_id,
                    model_version=self.model_version,
                )
            )
        return sorted(out, key=lambda r: r.confidence, reverse=True)

    def annotate(self, image_path: Path, results: list[DetectionResult], out_path: Path) -> Path:
        """Save the image with boxes drawn; returns out_path."""
        import cv2  # comes with ultralytics

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image {image_path}")
        thickness = max(2, round(max(image.shape[:2]) / 400))
        for r in results:
            x1, y1, x2, y2 = (int(round(v)) for v in r.box_xyxy)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), thickness)
            label = f"{r.cls} {r.confidence:.2f}"
            scale = thickness / 3
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thickness // 2))
            top = max(y1, th + base)
            cv2.rectangle(image, (x1, top - th - base), (x1 + tw, top), (0, 0, 255), -1)
            cv2.putText(
                image, label, (x1, top - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, thickness // 2)
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), image):
            raise ValueError(f"Could not write {out_path}")
        return out_path


def build_detector(cfg: DetectorConfig = DETECTOR) -> Any:
    """The upload pre-check chosen by cfg.backend, loaded and ready."""
    if cfg.backend == "mock":
        from app.services.mock_detector import MockDetector

        return MockDetector()
    if cfg.backend != "yolo":
        raise ValueError(f"DETECTOR must be 'yolo' or 'mock', got {cfg.backend!r}")
    detector = Detector(det_cfg=cfg)
    detector.load()
    return detector
