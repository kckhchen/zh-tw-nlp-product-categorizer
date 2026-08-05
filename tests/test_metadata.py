import json
import math

import pytest


def test_metadata_invariants():
    from app.main import model_path

    report_path = model_path.with_suffix(".report.json")
    if not report_path.exists():
        pytest.skip(f"no report alongside {model_path}")

    meta = json.loads(report_path.read_text(encoding="utf-8"))
    cfg, data, metrics = meta["config"], meta["data"], meta["metrics"]

    assert data["n_train_eval"] + data["n_test"] == data["n_train_final"]
    assert data["n_train_eval"] == pytest.approx(
        data["n_train_final"] * (1 - cfg["test_size"]), abs=2
    )

    required = math.ceil(max(cfg["cv"], cfg["calibration_cv"]) / (1 - cfg["test_size"]))
    assert cfg["min_samples"] >= required

    assert cfg["n_jobs"] >= 1

    assert data["n_features"] == sum(data["feature_breakdown"].values())

    for k in ("selection_f1_macro", "test_f1_macro", "test_accuracy"):
        assert 0 <= metrics[k] <= 1
