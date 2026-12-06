from pathlib import Path

import pytest

from ml import build


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        build.build_model("toaster.pt")


def test_init_guard_allows_coco_and_champion_only(tmp_path):
    from dataclasses import replace

    from config import RETRAIN

    retrain = replace(RETRAIN, champion=tmp_path / "champion.pt")
    assert build.assert_allowed_init(Path("yolo26n.pt"), retrain=retrain)
    assert build.assert_allowed_init(tmp_path / "champion.pt", retrain=retrain)
    for bad in (tmp_path / "runs" / "train" / "yolo26n" / "weights" / "best.pt", Path("TamAko783_best.pt")):
        with pytest.raises(ValueError):
            build.assert_allowed_init(bad, retrain=retrain)


def test_compile_train_args_epochs_override(tmp_path):
    assert build.compile_train_args("yolo26n.pt", tmp_path / "d.yaml", epochs=20)["epochs"] == 20


def test_compile_train_args_has_core_keys(tmp_path):
    args = build.compile_train_args("yolov8n.pt", tmp_path / "data.yaml")
    assert {"data", "imgsz", "epochs", "seed"} <= set(args)


def test_compile_train_args_pins_the_optimizer(tmp_path):
    args = build.compile_train_args("yolo26n.pt", tmp_path / "data.yaml", smoke=True)
    assert (args["optimizer"], args["lr0"], args["momentum"]) == ("MuSGD", 0.01, 0.9)


def test_data_yaml_from_disk_points_at_dataset_v1(tmp_path):
    from dataclasses import replace

    from config import DATASET_V1

    cfg = replace(DATASET_V1, output_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="build_dataset_v1"):
        build.build_data_yaml_from_disk(cfg)
    (tmp_path / "data.yaml").write_text("path: .\n")
    assert build.build_data_yaml_from_disk(cfg) == tmp_path / "data.yaml"


def test_compare_writes_one_row_per_model(tmp_path):
    import csv

    from ml.train import TrainResult, compare

    results = [
        TrainResult("yolov8n.pt", Path("a/best.pt"), {"mAP50-95": 0.3, "mAP50": 0.5, "AP50-95/D00": 0.2}),
        TrainResult("yolo26n.pt", Path("b/best.pt"), {"mAP50-95": 0.4, "mAP50": 0.6}),
    ]
    out = compare(results, tmp_path / "sub" / "cmp.csv")
    rows = list(csv.reader(out.open(encoding="utf-8")))
    assert rows[0] == ["model", "mAP50", "mAP50-95", "AP50-95/D00", "best_weights"]
    assert rows[2][0] == "yolo26n.pt" and rows[2][3] == ""


def test_build_exporter_returns_a_pi_exporter():
    exporter = build.build_exporter("pi")
    assert exporter.target == "pi"
    with pytest.raises(ValueError):
        build.build_exporter("toaster")
