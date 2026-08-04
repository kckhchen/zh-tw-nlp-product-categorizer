from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_api_contract():
    r = client.post("/api/v1/predict", json={"product_name": "羅技滑鼠"})
    # API must work
    assert r.status_code == 200
    body = r.json()
    # must return 3 resutls
    assert len(body["predictions"]) == 3
    # probs must be valid
    assert all(0 <= p["probability"] <= 1 for p in body["predictions"])
    # example map must work
    assert all(p["category"] != "UNKNOWN" for p in body["predictions"])


def test_api_rejects_bad_input():
    assert client.post("/api/v1/predict", json={}).status_code == 422
    assert client.post("/api/v1/predict", json={"product_name": ""}).status_code == 422
    assert (
        client.post("/api/v1/predict", json={"product_name": "x" * 500}).status_code
        == 422
    )
