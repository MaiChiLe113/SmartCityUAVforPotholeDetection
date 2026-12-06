"""Server upload pre-check (app/services/detector.py). Fake model objects; one real-weights test skips without them."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.services.detector import DetectionResult, Detector, build_detector, resolve_weights
from app.services.mock_detector import MockDetector
from config import DETECTOR, INFER

_MEDIA = Path(__file__).resolve().parents[1] / "mock" / "media"
MONITOR = {"X-Role": "monitor"}


class _Tensor(list):
    def tolist(self):
        return list(self)


class _FakeYolo:
    names = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}

    def __init__(self, boxes):
        self.boxes = boxes  # (cls_id, conf, xyxy)
        self.calls = []

    def predict(self, source, **kwargs):
        self.calls.append((source, kwargs))
        boxes = SimpleNamespace(
            cls=_Tensor(float(b[0]) for b in self.boxes),
            conf=_Tensor(b[1] for b in self.boxes),
            xyxy=_Tensor(list(b[2]) for b in self.boxes),
        )
        return [SimpleNamespace(boxes=boxes)]


def _detector(boxes, **det_overrides):
    model = _FakeYolo(boxes)
    det = Detector(
        weights=Path("fake.pt"), det_cfg=replace(DETECTOR, **det_overrides), model_loader=lambda _w: model
    )
    det.load()
    return det, model


def test_predict_applies_per_class_thresholds_and_sorts():
    det, model = _detector(
        [
            (2, 0.25, (10, 10, 50, 50)),  # D20 below its 0.287 threshold -> dropped
            (0, 0.25, (0, 0, 5, 5)),  # D00 above its 0.232 threshold -> kept
            (3, 0.91234, (1.04, 2.06, 3, 4)),  # D40 kept, rounded
        ]
    )
    out = det.predict(Path("x.jpg"), frame_id="report-7")
    assert [(r.cls, r.confidence) for r in out] == [("D40", 0.912), ("D00", 0.25)]
    assert out[0].box_xyxy == [1.0, 2.1, 3.0, 4.0]
    assert all(r.frame_id == "report-7" and r.model_version == DETECTOR.model_version for r in out)
    _, kwargs = model.calls[0]
    assert kwargs["conf"] == min(INFER.conf_thresholds.values())
    assert kwargs["imgsz"] == INFER.imgsz
    assert "device" not in kwargs


def test_predict_passes_device_when_set():
    det, model = _detector([], device="cpu")
    assert det.predict(Path("x.jpg"), frame_id="f") == []
    assert model.calls[0][1]["device"] == "cpu"


def test_load_rejects_classes_without_thresholds():
    model = _FakeYolo([])
    model.names = {0: "pothole"}
    det = Detector(weights=Path("fake.pt"), model_loader=lambda _w: model)
    with pytest.raises(ValueError, match="pothole"):
        det.load()


def test_resolve_weights_prefers_setting_then_first_existing_fallback(tmp_path):
    champion, best = tmp_path / "champion.pt", tmp_path / "best.pt"
    best.write_bytes(b"x")
    cfg = replace(DETECTOR, weights="", fallback_weights=(champion, best))
    assert resolve_weights(cfg) == best  # champion missing -> best.pt
    champion.write_bytes(b"x")
    assert resolve_weights(cfg) == champion
    assert resolve_weights(replace(cfg, weights=str(best))) == best
    with pytest.raises(FileNotFoundError):
        resolve_weights(replace(cfg, weights=str(tmp_path / "missing.pt")))
    with pytest.raises(FileNotFoundError):
        resolve_weights(replace(cfg, fallback_weights=(tmp_path / "none.pt",)))


def test_build_detector_backends():
    assert isinstance(build_detector(replace(DETECTOR, backend="mock")), MockDetector)
    with pytest.raises(ValueError, match="DETECTOR"):
        build_detector(replace(DETECTOR, backend="onnx"))


def test_annotate_writes_image(tmp_path):
    pytest.importorskip("cv2")
    det = Detector(weights=Path("fake.pt"))
    out = det.annotate(
        _MEDIA / "pothole-1.jpg",
        [DetectionResult("D40", 0.5, [10, 10, 100, 100], "f", "v")],
        tmp_path / "a.jpg",
    )
    assert out.is_file() and out.stat().st_size > 0


def test_upload_stores_real_detector_boxes_and_annotation(monkeypatch):
    pytest.importorskip("cv2")
    from app import main

    det, _ = _detector([(3, 0.8, (10, 20, 200, 220))])
    monkeypatch.setattr(main, "_build_detector", lambda: det)
    with TestClient(main.create_app()) as client:
        assert client.post("/dev/reset", headers=MONITOR).status_code == 200
        with (_MEDIA / "pothole-1.jpg").open("rb") as photo:
            res = client.post(
                "/reports",
                data={"lat": "10.7800", "lon": "106.7030"},
                files={"photo": ("pothole-1.jpg", photo, "image/jpeg")},
            )
        assert res.status_code == 201
        body = res.json()
        assert body["status"] == "under_review"
        [d] = body["detections"]
        assert (d["cls"], d["confidence"], d["deployment"]) == ("D40", 0.8, "server-fp32")
        assert d["annotated_url"].endswith(f"report-{body['id']}-annotated.jpg")
        assert client.get(d["annotated_url"]).status_code == 200


def test_upload_with_no_boxes_is_no_damage(monkeypatch):
    from app import main

    det, _ = _detector([(0, 0.1, (0, 0, 5, 5))])  # below threshold
    monkeypatch.setattr(main, "_build_detector", lambda: det)
    with TestClient(main.create_app()) as client:
        assert client.post("/dev/reset", headers=MONITOR).status_code == 200
        with (_MEDIA / "pothole-2.jpg").open("rb") as photo:
            res = client.post(
                "/reports",
                data={"lat": "10.7800", "lon": "106.7030"},
                files={"photo": ("pothole-2.jpg", photo, "image/jpeg")},
            )
        assert res.status_code == 201
        assert res.json()["status"] == "no_damage"
        assert res.json()["detections"] == []


def test_real_weights_predict_on_mock_photo():
    pytest.importorskip("ultralytics")
    try:
        weights = resolve_weights()
    except FileNotFoundError:
        pytest.skip("no server weights on this machine")
    det = Detector(weights=weights)
    det.load()
    out = det.predict(_MEDIA / "pothole-3.jpg", frame_id="f")
    assert all(r.cls in INFER.conf_thresholds and r.confidence >= INFER.conf_thresholds[r.cls] for r in out)
