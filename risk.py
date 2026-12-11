"""Transparent, rule-based risk scorer.

This is a logistic model with hand-set coefficients (risk_weights.json). It is
used for three things:
  1. ground truth for the synthetic training data,
  2. a fallback when no trained ML model is available,
  3. per-factor explanations ("why is this risky?") shown in the UI.

The same file is shipped to the frontend so the browser engine and the API
agree (a test enforces the copies are identical).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

WEIGHTS_PATH = Path(__file__).with_name("risk_weights.json")
WEIGHTS: dict = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))

WEATHER = tuple(WEIGHTS["weather"])
SURFACE = tuple(WEIGHTS["surface"])
TRAFFIC = tuple(WEIGHTS["traffic"])
ROAD_TYPE = tuple(WEIGHTS["road_type"])


@dataclass(frozen=True)
class Conditions:
    weather: str
    surface: str
    traffic: str
    road_type: str
    visibility_m: float
    speed_limit_kph: float
    hour: int

    def validate(self) -> None:
        for name, value, allowed in (
            ("weather", self.weather, WEATHER),
            ("surface", self.surface, SURFACE),
            ("traffic", self.traffic, TRAFFIC),
            ("road_type", self.road_type, ROAD_TYPE),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if not 0 <= self.hour <= 23:
            raise ValueError("hour must be between 0 and 23")
        if self.visibility_m < 0:
            raise ValueError("visibility_m must be >= 0")
        if not 5 <= self.speed_limit_kph <= 200:
            raise ValueError("speed_limit_kph must be between 5 and 200")


def is_night(hour: int) -> bool:
    return hour >= 20 or hour < 6


def factor_contributions(c: Conditions) -> dict[str, float]:
    """Log-odds contribution of each factor (positive = increases risk)."""
    w = WEIGHTS
    deficit_km = max(0.0, (w["visibility_reference_m"] - c.visibility_m) / 1000.0)
    speed_steps = max(0.0, (c.speed_limit_kph - 40.0) / 10.0)
    return {
        "weather": w["weather"][c.weather],
        "road_surface": w["surface"][c.surface],
        "traffic": w["traffic"][c.traffic],
        "road_type": w["road_type"][c.road_type],
        "night_driving": w["night"] if is_night(c.hour) else 0.0,
        "low_visibility": deficit_km * w["visibility_deficit_per_km"],
        "speed": speed_steps * w["speed_per_10kph_above_40"],
    }


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def rule_probability(c: Conditions) -> float:
    c.validate()
    logit = WEIGHTS["intercept"] + sum(factor_contributions(c).values())
    return sigmoid(logit)


def level_for(probability: float) -> str:
    lv = WEIGHTS["levels"]
    if probability < lv["low"]:
        return "Low"
    if probability < lv["moderate"]:
        return "Moderate"
    if probability < lv["high"]:
        return "High"
    return "Critical"


RECOMMENDATIONS = {
    "weather": "Adverse weather: reduce speed and increase following distance.",
    "road_surface": "Poor road surface: avoid sudden braking and sharp steering.",
    "traffic": "Heavy traffic: stay alert for sudden stops and lane changes.",
    "night_driving": "Night driving: use headlights properly and avoid fatigue.",
    "low_visibility": "Low visibility: use fog lamps/low beam and slow down.",
    "speed": "High speed limit stretch: stay at or below the limit.",
    "road_type": "Road type adds baseline exposure: remain attentive.",
}


def explain(c: Conditions, top_n: int = 3) -> list[dict]:
    """Top contributing factors with human-readable advice."""
    contribs = factor_contributions(c)
    ranked = sorted(contribs.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {"factor": name, "impact": round(value, 3), "advice": RECOMMENDATIONS[name]}
        for name, value in ranked[:top_n]
        if value > 0.15
    ]
