import sys
import os
import argparse
import pandas as pd
from pathlib import Path
from fastapi.testclient import TestClient
import logging
from collections import Counter

BATCH_SIZE = 100
ROOT = Path(__file__).resolve().parents[1]

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s - %(levelname)s]  %(message)s"
)
logger = logging.getLogger(__name__)


def _check_golden_set(df, feature_col, label_col):
    missing = [c for c in (feature_col, label_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Column not found: {missing}. Available: {list(df.columns)}")
    if len(df) == 0:
        raise ValueError("Golden set is empty")


def _read_golden_set(file_path, feature_col, label_col):
    df = pd.read_csv(file_path)
    _check_golden_set(df, feature_col, label_col)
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


def _print_report(model_path, test_path, total, hits_1, hits_3, threshold):
    passed = hits_3 / total >= threshold
    logger.info(f"Model: {model_path.resolve()}")
    logger.info(f"Golden set: {test_path.resolve()} ({total} rows)")
    print(f"Top-1 hit rate: {hits_1 / total:.3f}")
    print(f"Top-3 hit rate: {hits_3 / total:.3f}")
    print(f"Threshold: {threshold}")
    print(f"Pass ? {passed}")
    sys.exit(0 if passed else 1)


def evaluate(test_path, model_path, threshold, feature_col, label_col):
    os.environ["MODEL_PATH"] = str(model_path)
    os.environ.pop("USE_EXAMPLE_MODEL", None)
    from app.main import app

    client = TestClient(app)
    hits_1 = 0
    hits_3 = 0
    features, labels = _read_golden_set(test_path, feature_col, label_col)

    total = len(features)
    failed_cases = []

    results = _predict_all(client, features, BATCH_SIZE)

    predicted_ids = [[p["id"] for p in result["predictions"]] for result in results]
    id_to_name = {
        p["id"]: p["category"] for result in results for p in result["predictions"]
    }

    seen, missed = Counter(), Counter()
    for label, top3 in zip(labels, predicted_ids):
        seen[label] += 1
        if label not in top3:
            missed[label] += 1

    overlap = set(map(str, labels)) & {
        p for r in results for p in [x["id"] for x in r["predictions"]]
    }
    if not overlap:
        raise ValueError(
            "golden set categories and model categories mismatch. Please make sure --y and cat_map align."
        )

    worst = sorted(missed.items(), key=lambda kv: kv[1] / seen[kv[0]], reverse=True)[:5]
    print("\nWorst categories (top-3 miss rate):")
    for cid, n_miss in worst:
        print(
            f"  {cid} {id_to_name.get(cid, '?'):16s} {n_miss/seen[cid]:.2f}  ({n_miss}/{seen[cid]} missed)"
        )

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

    _print_report(model_path, test_path, total, hits_1, hits_3, threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        type=str,
        default=ROOT / "tests/example_golden_test_set.csv",
        help="Path to golden dataset",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=ROOT / "models/example_categorizer.joblib",
        help="Path to model",
    )

    parser.add_argument(
        "--threshold", type=float, default=0.85, help="Threshold for pass"
    )

    parser.add_argument("--X", type=str, default="product_name", help="feature col")
    parser.add_argument("--y", type=str, default="cat_id", help="label col")

    args = parser.parse_args()

    evaluate(args.test, args.model, args.threshold, args.X, args.y)
