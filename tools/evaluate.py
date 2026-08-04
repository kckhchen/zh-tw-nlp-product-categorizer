import sys
import os
import argparse
import pandas as pd
from pathlib import Path
from fastapi.testclient import TestClient

BATCH_SIZE = 100

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def _read_golden_set(file_path, feature_col, label_col):
    df = pd.read_csv(file_path)
    features = df[feature_col].to_list()
    labels = df[label_col].to_list()

    return features, labels


def _predict_all(client, features, batch_size=BATCH_SIZE):
    out = []
    for i in range(0, len(features), batch_size):
        chunk = features[i : i + batch_size]
        r = client.post("/api/v1/predict/batch", json={"product_names": chunk})
        if r.status_code != 200:
            raise RuntimeError(
                f"batch {i}-{i+len(chunk)} failed: {r.status_code} {r.text[:300]}"
            )
        out.extend(r.json()["results"])
    return out


def _print_report(model_path, total, hits_1, hits_3, threshold):
    print(f"Model: {model_path}")
    print(f"Golden set: {total} rows")
    print(f"Top-1 hit rate: {hits_1 / total:.3f}")
    print(f"Top-3 hit rate: {hits_3 / total:.3f}")
    print(f"Threshold: {threshold}")
    print(f"Pass ? {hits_3 / total > threshold}")


def test_top3_hit_rate(test_path, model_path, threshold, feature_col, label_col):
    os.environ["MODEL_PATH"] = model_path
    from app.main import app

    client = TestClient(app)
    hits_1 = 0
    hits_3 = 0
    features, labels = _read_golden_set(test_path, feature_col, label_col)

    total = len(features)
    failed_cases = []

    data = _predict_all(client, features, BATCH_SIZE)

    predicted_ids = [[p["id"] for p in result["predictions"]] for result in data]

    for idx, label in enumerate(labels):
        label = str(label)
        if label == predicted_ids[idx][0]:
            hits_1 += 1
        if label in predicted_ids[idx]:
            hits_3 += 1
        else:
            failed_cases.append(
                {
                    "query": features[idx],
                    "expected_id": label,
                    "actual_top3_ids": predicted_ids[idx],
                }
            )

    _print_report(model_path, total, hits_1, hits_3, threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        type=str,
        default="tests/example_golden_test_set.csv",
        help="Path to golden dataset",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/example_categorizer.joblib",
        help="Path to model",
    )

    parser.add_argument(
        "--threshold", type=float, default=0.85, help="Threshold for pass"
    )

    parser.add_argument("--X", type=str, default="product_name", help="feature col")
    parser.add_argument("--y", type=str, default="cat_id", help="label col")

    args = parser.parse_args()

    test_top3_hit_rate(args.test, args.model, args.threshold, args.X, args.y)
