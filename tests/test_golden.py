from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

THRESHOLD = 0.85

GOLDEN = [
    ("Logitech 羅技 G304 無線電競滑鼠", "1012"),
    ("Nike Air Force 1 全白 休閒鞋 男", "1214"),
    ("Apple iPhone 15 Pro Max 256G", "1110"),
    ("花王 蕾妮亞 零觸感特薄 衛生棉", "1310"),
    ("Nintendo Switch 薩爾達傳說 王國之淚", "1411"),
]


def test_top3_hit_rate():
    hits = 0
    total = len(GOLDEN)
    failed_cases = []

    for product_name, expected_id in GOLDEN:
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
    threshold = THRESHOLD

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
