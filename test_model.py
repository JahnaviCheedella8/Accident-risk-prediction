from app.data import generate_dataset
from app.model import RiskPredictor, train
from app.risk import Conditions


def test_dataset_shape_and_labels():
    df = generate_dataset(500, seed=1)
    assert len(df) == 500
    assert set(df["accident"].unique()) <= {0, 1}


def test_training_beats_chance(tmp_path, monkeypatch):
    import app.model as m

    monkeypatch.setattr(m, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(m, "MODEL_PATH", tmp_path / "risk_model.joblib")
    monkeypatch.setattr(m, "METRICS_PATH", tmp_path / "metrics.json")
    metrics = train(n_samples=4000, seed=7)
    assert metrics["roc_auc"] > 0.7

    p = RiskPredictor(tmp_path / "risk_model.joblib")
    assert p.engine == "ml"
    safe = p.predict(Conditions("clear", "dry", "low", "urban", 10000, 40, 12))
    bad = p.predict(Conditions("storm", "icy", "high", "rural", 200, 100, 23))
    assert bad["risk_probability"] > safe["risk_probability"]


def test_rules_fallback_without_model(tmp_path):
    p = RiskPredictor(tmp_path / "missing.joblib")
    assert p.engine == "rules"
    out = p.predict(Conditions("fog", "wet", "high", "highway", 300, 80, 22))
    assert out["risk_level"] in {"Low", "Moderate", "High", "Critical"}
