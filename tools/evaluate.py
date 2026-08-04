import sys
import os
import argparse
import logging
import json
import pandas as pd
from pathlib import Path
from fastapi.testclient import TestClient
from collections import Counter
from dataclasses import dataclass

BATCH_SIZE = 100
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class EvalResult:
    total: int
    hits_1: int
    hits_3: int
    threshold: float
    seen: Counter
    missed: Counter
    failed_cases: list

    @property
    def top1(self) -> float:
        return self.hits_1 / self.total

    @property
    def top3(self) -> float:
        return self.hits_3 / self.total

    @property
    def passed(self) -> bool:
        return self.top3 >= self.threshold


def _check_golden_set(df, feature_col, label_col):
    missing = [c for c in (feature_col, label_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Column not found: {missing}. Available: {list(df.columns)}")
    if len(df) == 0:
        raise ValueError("Golden set is empty")


def _read_golden_set(file_path, feature_col, label_col):
    df = pd.read_csv(file_path, dtype=str)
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


def _validate_results(features, labels, results):
    if len(results) != len(features):
        raise RuntimeError(f"expected {len(features)} results, got {len(results)}")
    overlap = set(labels) & {
        p for r in results for p in [x["id"] for x in r["predictions"]]
    }
    if not overlap:
        raise ValueError(
            "golden set categories and model categories mismatch. Please make sure --y and cat_map align."
        )


def _calculate_hits(features, labels, threshold, results, id_to_name):
    predicted_ids = [[p["id"] for p in result["predictions"]] for result in results]
    hits_1 = hits_3 = 0
    seen, missed = Counter(), Counter()
    failed_cases = []

    for query, label, top3 in zip(features, labels, predicted_ids):
        seen[label] += 1

        if label == top3[0]:
            hits_1 += 1
        if label in top3:
            hits_3 += 1
        else:
            missed[label] += 1
            failed_cases.append(
                {
                    "query": query,
                    "expected_id": label,
                    "actual_top3_ids": top3,
                    "expected_category": id_to_name[label],
                    "actual_top3_categories": [id_to_name.get(id, "?") for id in top3],
                }
            )

    total = sum(seen.values())

    return EvalResult(
        total=total,
        hits_1=hits_1,
        hits_3=hits_3,
        threshold=threshold,
        seen=seen,
        missed=missed,
        failed_cases=failed_cases,
    )


def _print_report(model_path, test_path, id_to_name, r: EvalResult) -> None:
    print()
    print(f"Model      : {model_path.resolve()}")
    print(
        f"Golden set : {test_path.resolve()}  ({r.total} rows, {len(r.seen)} categories)"
    )
    print()
    print(f"Top-1 hit rate : {r.top1:.1%}")
    print(f"Top-3 hit rate : {r.top3:.1%}   (threshold {r.threshold:.1%})")

    if r.missed:
        print()
        print("Worst categories by top-3 miss rate:")
        # tie breakers: miss rate -> miss count -> cid
        worst = sorted(
            r.missed,
            key=lambda c: (-r.missed[c] / r.seen[c], -r.missed[c], c),
        )[:5]
        for cid in worst:
            rate = r.missed[cid] / r.seen[cid]
            print(
                f"  {cid:>6}  {id_to_name.get(cid, '?'):<16} {rate:>6.1%}  ({r.missed[cid]}/{r.seen[cid]})"
            )

    print()
    print("PASS" if r.passed else "FAIL")


def _export_result(model_path, test_path, out_path, id_to_name, r: EvalResult):
    out_path.write_text(
        json.dumps(
            {
                "model": str(model_path),
                "golden_set": str(test_path),
                "total": r.total,
                "top1": r.top1,
                "top3": r.top3,
                "passed": r.passed,
                "per_category": {
                    c: {
                        "name": id_to_name.get(c, "?"),
                        "seen": r.seen[c],
                        "missed": r.missed[c],
                        "miss_rate": f"{r.missed[c] / r.seen[c]:.1%}",
                    }
                    for c in r.seen
                },
                "failed_cases": r.failed_cases,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nReport exported to {out_path}")


def evaluate(test_path, model_path, threshold, feature_col, label_col, out_path):
    os.environ["MODEL_PATH"] = str(model_path)
    os.environ.pop("USE_EXAMPLE_MODEL", None)
    from app.main import app

    logging.getLogger("httpx2").setLevel(logging.WARNING)

    client = TestClient(app)
    features, labels = _read_golden_set(test_path, feature_col, label_col)
    results = _predict_all(client, features, BATCH_SIZE)
    _validate_results(features, labels, results)

    id_to_name = {p["id"]: p["category"] for res in results for p in res["predictions"]}
    eval_result = _calculate_hits(features, labels, threshold, results, id_to_name)
    _print_report(model_path, test_path, id_to_name, eval_result)

    if out_path:
        _export_result(model_path, test_path, out_path, id_to_name, eval_result)

    sys.exit(0 if eval_result.passed else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        type=Path,
        default=ROOT / "data/example_test_set.csv",
        help="Path to golden dataset",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models/example_categorizer.joblib",
        help="Path to model",
    )

    parser.add_argument(
        "--threshold", type=float, default=0.85, help="Threshold for pass"
    )

    parser.add_argument("--X", type=str, default="product_name", help="feature col")
    parser.add_argument("--y", type=str, default="cat_id", help="label col")
    parser.add_argument(
        "--out", type=Path, default=None, help="Path for exported json report"
    )

    args = parser.parse_args()

    evaluate(args.test, args.model, args.threshold, args.X, args.y, args.out)
