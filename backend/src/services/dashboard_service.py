from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
INGESTED_DIR = DATA_DIR / "ingested"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "evaluation"
MODELS_DIR = BASE_DIR / "models"
REGISTRY_DIR = DATA_DIR / "registry"
REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

REGISTRY_FILE = REGISTRY_DIR / "ticker_registry.json"

DEFAULT_TICKERS = {
    "1120": {"name": "Al Rajhi Bank", "sector": "Banking", "description": "Large-cap Saudi banking exposure."},
    "2010": {"name": "SABIC", "sector": "Materials", "description": "Petrochemicals and industrial materials."},
    "2222": {"name": "Saudi Aramco", "sector": "Energy", "description": "Energy/oil macro sensitivity."},
    "4110": {"name": "Tawuniya", "sector": "Insurance", "description": "Insurance and defensive financial exposure."},
    "7010": {"name": "STC", "sector": "Telecom", "description": "Telecom and digital services exposure."},
    "4003": {"name": "eXtra", "sector": "Consumer", "description": "Consumer/electronics retail exposure."},
    "4004": {"name": "Dallah Healthcare", "sector": "Healthcare", "description": "Healthcare defensive exposure."},
    "7203": {"name": "Elm", "sector": "Software", "description": "Software and digital transformation exposure."},
}


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_ticker_registry() -> Dict[str, Dict[str, Any]]:
    registry = dict(DEFAULT_TICKERS)
    overlay = _read_json(REGISTRY_FILE, {})
    for ticker, meta in overlay.items():
        registry[str(ticker)] = {**registry.get(str(ticker), {}), **meta}
    return registry


def save_ticker_registry(registry: Dict[str, Dict[str, Any]]) -> None:
    REGISTRY_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def load_ohlc() -> pd.DataFrame:
    path = PROCESSED_DIR / "ohlc_tdwl.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["ticker"] = df["ticker"].astype(str)
    return df


def load_news() -> pd.DataFrame:
    path = INGESTED_DIR / "tdwl_news_announcements.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    for col in ["date", "published_at", "datetime", "created_at"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if "ticker" in df.columns:
        df["ticker"] = df["ticker"].astype(str)
    elif "symbol" in df.columns:
        df["ticker"] = df["symbol"].astype(str)
    else:
        df["ticker"] = ""
    if "item_type" not in df.columns:
        df["item_type"] = "news"
    return df


def load_metrics() -> Dict[str, Any]:
    path = EVAL_DIR / "evaluation_metrics.json"
    return _read_json(path, {})


def latest_market_date(ohlc: pd.DataFrame) -> str | None:
    if ohlc.empty or "date" not in ohlc.columns:
        return None
    dt = ohlc["date"].max()
    return None if pd.isna(dt) else dt.date().isoformat()


def compute_ticker_statuses() -> List[Dict[str, Any]]:
    registry = load_ticker_registry()
    ohlc = load_ohlc()
    news = load_news()

    out = []
    for ticker, meta in registry.items():
        t_ohlc = ohlc[ohlc["ticker"] == ticker] if not ohlc.empty else pd.DataFrame()
        t_news = news[news["ticker"] == ticker] if not news.empty else pd.DataFrame()

        announcements_ready = False
        news_ready = False
        latest_item_date = None

        if not t_news.empty:
            news_ready = (t_news["item_type"] == "news").any()
            announcements_ready = (t_news["item_type"] == "announcement").any()

            date_col = None
            for c in ["published_at", "datetime", "created_at", "date"]:
                if c in t_news.columns:
                    date_col = c
                    break
            if date_col:
                mx = t_news[date_col].max()
                if pd.notna(mx):
                    latest_item_date = mx.date().isoformat()

        ohlc_ready = not t_ohlc.empty
        trained = ohlc_ready and (news_ready or announcements_ready)

        if trained:
            status = "ready"
            reason = "OHLC and text evidence available"
        elif ohlc_ready:
            status = "ohlc_only"
            reason = "OHLC available but no linked company text yet"
        else:
            status = "data_pending"
            reason = "Ticker added to registry but not yet onboarded"

        out.append(
            {
                "ticker": ticker,
                "name": meta.get("name", ticker),
                "sector": meta.get("sector", "General"),
                "description": meta.get("description", ""),
                "ohlc_ready": ohlc_ready,
                "news_ready": news_ready,
                "announcements_ready": announcements_ready,
                "trained": trained,
                "status": status,
                "reason": reason,
                "latest_item_date": latest_item_date,
            }
        )

    return sorted(out, key=lambda x: x["ticker"])


def dashboard_summary() -> Dict[str, Any]:
    statuses = compute_ticker_statuses()
    metrics = load_metrics()
    ohlc = load_ohlc()

    active_model = "xgboost"
    active_metrics = None

    if isinstance(metrics, dict):
        maybe_models = metrics.get("models")
        if isinstance(maybe_models, list):
            for m in maybe_models:
                if str(m.get("name", "")).lower() == active_model:
                    active_metrics = m
                    break

    ready = sum(1 for s in statuses if s["status"] == "ready")
    pending = sum(1 for s in statuses if s["status"] == "data_pending")
    fallback = sum(1 for s in statuses if s["status"] == "ohlc_only")

    return {
        "coverage": {
            "tickers_total": len(statuses),
            "tickers_ready": ready,
            "tickers_no_data": pending,
            "tickers_fallback_only": fallback,
            "latest_market_date": latest_market_date(ohlc),
        },
        "active_model": {
            "name": active_model,
            "feature_mode": "inline",
            "accuracy": float(active_metrics.get("accuracy", 0.0)) if active_metrics else 0.0,
            "auc": float(active_metrics.get("auc", 0.0)) if active_metrics else 0.0,
            "last_trained_at": None,
        },
        "signal_state": {
            "live_signals_available": ready + fallback,
            "fallback_signals": fallback,
            "macro_regime": "unknown",
        },
    }