import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.mark.model_quality
def test_top3_hit_rate(golden_data, threshold):
    hits = 0
    total = len(golden_data)
    failed_cases = []

    for product_name, expected_id in golden_data:
        response = client.post(
            "/api/v1/predict",
            json={"product_name": product_name},
        )

        assert response.status_code == 200, f"API failed for: {product_name}"

        data = response.json()

        predicted_ids = [p["id"] for p in data["predictions"]]

        if expected_id in predicted_ids:
            hits += 1
        else:
            failed_cases.append(
                {
                    "query": product_name,
                    "expected_id": expected_id,
                    "actual_top3_ids": predicted_ids,
                }
            )

    hit_rate = hits / total

    print(f"Total: {total} | Hits: {hits} | Failed: {len(failed_cases)}")
    print(f"Hit Rate: {hit_rate * 100:.2f}% (Threshold: {threshold * 100}%)")

    if failed_cases:
        print(f"Failed Cases:")
        for case in failed_cases:
            print(f"Product: {case['query']}")
            print(
                f"Expected: {case['expected_id']} | Predicted: {case['actual_top3_ids']}"
            )

    assert hit_rate >= threshold, f"Hit Rate: {hit_rate}"
