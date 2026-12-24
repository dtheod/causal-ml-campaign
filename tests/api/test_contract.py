from api.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    assert "model_version" in r.json()


def test_offer_contract():
    r = client.post("/offer", json={"features": {"days_since_lapse": 40}})
    assert r.status_code == 200
    body = r.json()
    assert body["chosen_offer"] == "no_offer"
    assert set(body["uplift_per_arm"]) == {"reminder_only", "discount_20", "discount_40"}
