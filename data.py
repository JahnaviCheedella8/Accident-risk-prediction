"""Synthetic training-data generator.

No real accident dataset is bundled. Labels are sampled from the rule-based
probability (risk.py) so the ML model learns a realistic, explainable surface.
Swap `generate_dataset` for a loader of real data (e.g. a CSV of police-reported
accidents joined with weather) without touching the rest of the pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .risk import ROAD_TYPE, SURFACE, TRAFFIC, WEATHER, Conditions, rule_probability

FEATURES = [
    "weather",
    "surface",
    "traffic",
    "road_type",
    "visibility_m",
    "speed_limit_kph",
    "hour",
]


def generate_dataset(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weather = rng.choice(WEATHER, n, p=[0.40, 0.25, 0.15, 0.08, 0.04, 0.08])
    surface = np.where(
        np.isin(weather, ["rain", "storm"]),
        rng.choice(SURFACE, n, p=[0.1, 0.8, 0.0, 0.1]),
        rng.choice(SURFACE, n, p=[0.82, 0.05, 0.05, 0.08]),
    )
    traffic = rng.choice(TRAFFIC, n, p=[0.35, 0.40, 0.25])
    road_type = rng.choice(ROAD_TYPE, n, p=[0.35, 0.40, 0.25])
    visibility = np.where(
        np.isin(weather, ["fog", "storm", "snow"]),
        rng.uniform(50, 2500, n),
        rng.uniform(1500, 10000, n),
    )
    speed = rng.choice([30, 40, 50, 60, 80, 100, 120], n, p=[0.1, 0.15, 0.25, 0.2, 0.15, 0.1, 0.05])
    hour = rng.integers(0, 24, n)

    df = pd.DataFrame(
        {
            "weather": weather,
            "surface": surface,
            "traffic": traffic,
            "road_type": road_type,
            "visibility_m": visibility.round(0),
            "speed_limit_kph": speed,
            "hour": hour,
        }
    )
    probs = np.array(
        [
            rule_probability(
                Conditions(
                    r.weather, r.surface, r.traffic, r.road_type,
                    float(r.visibility_m), float(r.speed_limit_kph), int(r.hour),
                )
            )
            for r in df.itertuples()
        ]
    )
    df["accident"] = (rng.random(n) < probs).astype(int)
    return df
