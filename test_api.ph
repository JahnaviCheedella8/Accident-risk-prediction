import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/api/health").json()["status"] == "ok"


def test_predict_ok():
    r = client.post("/api/predict", json={"weather": "fog", "surface": "wet", "traffic": "high",
                                          "road_type": "highway", "visibility_m": 300,
                                          "speed_limit_kph": 80, "hour": 22})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["risk_probability"] <= 1
    assert body["risk_level"] in {"Low", "Moderate", "High", "Critical"}


def test_predict_rejects_bad_category():
    r = client.post("/api/predict", json={"weather": "hail"})
    assert r.status_code == 422


def test_hotspots():
    assert len(client.get("/api/hotspots").json()["hotspots"]) > 0
