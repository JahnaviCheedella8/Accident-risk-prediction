"""FastAPI application.

Run locally:  uvicorn app.main:app --reload --port 8000   (from ./backend)
Docs:         http://localhost:8000/docs
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .model import METRICS_PATH, RiskPredictor
from .risk import ROAD_TYPE, SURFACE, TRAFFIC, WEATHER, Conditions

app = FastAPI(title="RoadSense AI", version=__version__,
              description="AI-based road accident risk prediction (BTech PSP project).")

origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

predictor = RiskPredictor()
HOTSPOTS = json.loads(Path(__file__).with_name("hotspots.json").read_text(encoding="utf-8"))


class PredictRequest(BaseModel):
    weather: str = Field("clear", examples=list(WEATHER))
    surface: str = Field("dry", examples=list(SURFACE))
    traffic: str = Field("medium", examples=list(TRAFFIC))
    road_type: str = Field("urban", examples=list(ROAD_TYPE))
    visibility_m: float = Field(8000, ge=0, le=20000)
    speed_limit_kph: float = Field(50, ge=5, le=200)
    hour: int = Field(12, ge=0, le=23)


@app.get("/api/health")
def health():
    return {"status": "ok", "version": __version__, "engine": predictor.engine}


@app.post("/api/predict")
def predict(req: PredictRequest):
    try:
        return predictor.predict(Conditions(**req.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/hotspots")
def hotspots():
    return HOTSPOTS


@app.get("/api/model")
def model_info():
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
    return {"engine": predictor.engine, "metrics": metrics}


# Single-container deployment: serve the static dashboard from the same app.
_frontend = Path(os.getenv("FRONTEND_DIR", Path(__file__).resolve().parents[2] / "frontend"))
if _frontend.is_dir():
    app.mount("/", StaticFiles(directory=_frontend, html=True), name="frontend")
