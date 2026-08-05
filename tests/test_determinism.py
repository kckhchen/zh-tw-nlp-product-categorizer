import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_training_is_deterministic(tmp_path):
    for i in (1, 2):
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/trainer.py"),
                "--data",
                str(ROOT / "data/example_training_data.csv"),
                "--X",
                "product_name",
                "--y",
                "cat_id",
                "--map",
                str(ROOT / "data/example_cat_map.csv"),
                "--output",
                str(tmp_path / f"m{i}.joblib"),
            ],
            check=True,
        )
    a, b = (joblib.load(tmp_path / f"m{i}.joblib") for i in (1, 2))
    df = pd.read_csv(ROOT / "data/example_training_data.csv")
    probe = df["product_name"].tolist()

    assert a["meta"]["model_info"] == b["meta"]["model_info"]

    assert list(a["pipeline"].predict(probe)) == list(b["pipeline"].predict(probe))

    np.testing.assert_allclose(
        a["pipeline"].predict_proba(probe),
        b["pipeline"].predict_proba(probe),
        rtol=1e-9,
        atol=1e-12,
    )
