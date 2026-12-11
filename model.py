"""ML model: training, persistence and inference."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data import FEATURES, generate_dataset
from .risk import Conditions, explain, level_for, rule_probability

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "risk_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

CATEGORICAL = ["weather", "surface", "traffic", "road_type"]
NUMERIC = ["visibility_m", "speed_limit_kph", "hour"]


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])


def train(n_samples: int = 20000, seed: int = 42, save: bool = True) -> dict:
    df = generate_dataset(n_samples, seed)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["accident"], test_size=0.2, random_state=seed, stratify=df["accident"]
    )
    pipe = build_pipeline().fit(X_train, y_train)
    auc = float(roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))
    metrics = {
        "roc_auc": round(auc, 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate": round(float(df["accident"].mean()), 4),
        "data": "synthetic",
    }
    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class RiskPredictor:
    """Uses the trained model when present, else the rule-based scorer."""

    def __init__(self, model_path: Path = MODEL_PATH):
        self.pipeline = joblib.load(model_path) if model_path.exists() else None

    @property
    def engine(self) -> str:
        return "ml" if self.pipeline is not None else "rules"

    def predict(self, c: Conditions) -> dict:
        c.validate()
        rule_p = rule_probability(c)
        if self.pipeline is not None:
            row = pd.DataFrame([{
                "weather": c.weather, "surface": c.surface, "traffic": c.traffic,
                "road_type": c.road_type, "visibility_m": c.visibility_m,
                "speed_limit_kph": c.speed_limit_kph, "hour": c.hour,
            }])
            p = float(self.pipeline.predict_proba(row[FEATURES])[0, 1])
        else:
            p = rule_p
        return {
            "risk_probability": round(p, 4),
            "risk_score": round(p * 100, 1),
            "risk_level": level_for(p),
            "engine": self.engine,
            "factors": explain(c),
        }


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
