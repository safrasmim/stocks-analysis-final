from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.services.dashboard_service import (
    compute_ticker_statuses,
    dashboard_summary,
    load_metrics,
    load_ticker_registry,
    save_ticker_registry,
)
from src.services.signal_service import live_signal_for_ticker

import subprocess
import sys


app = FastAPI(title="Tadawul Signal Studio API")


class AddTickerRequest(BaseModel):
    ticker: str = Field(..., description="Ticker code")
    name: str
    sector: str
    description: str = ""
    start_date: str = "2022-01-01"
    include_global_news: bool = True
    retrain_after: bool = True


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/tickers")
def tickers():
    return load_ticker_registry()


@app.get("/tickers/status")
def ticker_status():
    return compute_ticker_statuses()


@app.get("/dashboard/summary")
def get_dashboard_summary():
    return dashboard_summary()


@app.get("/models/metrics")
def model_metrics():
    raw = load_metrics()
    if isinstance(raw, dict) and "models" in raw:
        return raw

    # fallback if evaluation json format is a flat dict
    models = []
    if isinstance(raw, dict):
        for name, metrics in raw.items():
            if isinstance(metrics, dict):
                models.append(
                    {
                        "name": name,
                        "accuracy": float(metrics.get("accuracy", 0.0)),
                        "precision": float(metrics.get("precision", 0.0)),
                        "recall": float(metrics.get("recall", 0.0)),
                        "f1": float(metrics.get("f1", 0.0)),
                        "auc": float(metrics.get("auc", 0.0)),
                    }
                )

    return {
        "active_model": "xgboost",
        "feature_mode": "inline",
        "models": models,
    }


@app.get("/predict/ticker/live")
def predict_ticker_live(ticker: str):
    registry = load_ticker_registry()
    if str(ticker) not in registry:
        raise HTTPException(status_code=404, detail=f"Ticker {ticker} not found in registry")
    return live_signal_for_ticker(str(ticker))


def _run_onboarding_pipeline(ticker: str, start_date: str, retrain_after: bool):
    backend_dir = Path(__file__).resolve().parents[1]
    python_exe = sys.executable

    # These assume your scripts already exist.
    subprocess.run([python_exe, "scripts/build_sid_map.py"], cwd=backend_dir.parent, check=False)
    subprocess.run([python_exe, "scripts/fetch_mubasher_ohlc.py", "--start", start_date], cwd=backend_dir.parent, check=False)
    subprocess.run([python_exe, "scripts/fetch_tdwl_news_announcements.py", "--start", start_date], cwd=backend_dir.parent, check=False)
    subprocess.run(
        [
            python_exe,
            "scripts/build_training_from_ohlc.py",
            "--ohlc",
            "data/processed/ohlc_tdwl.csv",
            "--news",
            "data/ingested/tdwl_news_announcements.parquet",
            "--out",
            "data/processed/real_training_data.csv",
            "--label",
            "next_day",
        ],
        cwd=backend_dir.parent,
        check=False,
    )

    if retrain_after:
        subprocess.run(
            [
                python_exe,
                "scripts/train_all_models.py",
                "--data",
                "data/processed/real_training_data.csv",
                "--feature-mode",
                "inline",
            ],
            cwd=backend_dir.parent,
            check=False,
        )
        subprocess.run([python_exe, "scripts/evaluate_all_models.py"], cwd=backend_dir.parent, check=False)


@app.post("/tickers/add")
def add_ticker(req: AddTickerRequest, background_tasks: BackgroundTasks):
    registry = load_ticker_registry()
    registry[str(req.ticker)] = {
        "name": req.name,
        "sector": req.sector,
        "description": req.description,
        "include_global_news": req.include_global_news,
        "start_date": req.start_date,
    }
    save_ticker_registry(registry)

    background_tasks.add_task(_run_onboarding_pipeline, str(req.ticker), req.start_date, req.retrain_after)

    return {
        "accepted": True,
        "ticker": req.ticker,
        "message": "Ticker added to registry and onboarding started in background.",
    }