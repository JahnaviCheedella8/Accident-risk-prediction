import json
from pathlib import Path

import pytest

from app.risk import Conditions, explain, level_for, rule_probability

ROOT = Path(__file__).resolve().parents[2]

SAFE = Conditions("clear", "dry", "low", "urban", 10000, 40, 12)
WORST = Conditions("storm", "icy", "high", "rural", 200, 100, 23)


def test_safe_is_low_and_worst_is_critical():
    assert level_for(rule_probability(SAFE)) == "Low"
    assert level_for(rule_probability(WORST)) == "Critical"


def test_monotonic_in_weather_severity():
    probs = [
        rule_probability(Conditions(w, "dry", "medium", "urban", 8000, 50, 12))
        for w in ("clear", "rain", "fog", "storm")
    ]
    assert probs == sorted(probs)


def test_night_increases_risk():
    day = Conditions("clear", "dry", "medium", "urban", 8000, 50, 12)
    night = Conditions("clear", "dry", "medium", "urban", 8000, 50, 23)
    assert rule_probability(night) > rule_probability(day)


def test_lower_visibility_increases_risk():
    a = Conditions("clear", "dry", "medium", "urban", 8000, 50, 12)
    b = Conditions("clear", "dry", "medium", "urban", 300, 50, 12)
    assert rule_probability(b) > rule_probability(a)


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        rule_probability(Conditions("hail", "dry", "low", "urban", 5000, 50, 12))
    with pytest.raises(ValueError):
        rule_probability(Conditions("clear", "dry", "low", "urban", 5000, 50, 30))


def test_explain_returns_top_factors():
    factors = explain(WORST)
    assert 1 <= len(factors) <= 3
    assert all(f["impact"] > 0 for f in factors)


def test_frontend_weights_copy_is_identical():
    src = (ROOT / "backend" / "app" / "risk_weights.json").read_text()
    copy = (ROOT / "frontend" / "risk_weights.json").read_text()
    assert json.loads(src) == json.loads(copy), "run scripts/sync_weights.sh"
