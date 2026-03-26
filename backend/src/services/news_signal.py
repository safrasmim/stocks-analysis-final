from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..config import DATA_FILES, EVENT_IMPORTANCE, settings
from ..features.macro_events import macro_score_from_text

POSITIVE_TERMS = [
    "profit rises", "profit jump", "dividend", "contract award", "wins contract", "growth",
    "upgrade", "guidance raised", "launch", "expands", "buyback", "partnership",
]
NEGATIVE_TERMS = [
    "profit falls", "loss widens", "downgrade", "lawsuit", "fine", "suspension",
    "guidance cut", "misses", "decline", "delay", "cancelled", "resigns",
]
EVENT_MAP = {
    "earnings": ["earnings", "quarterly", "annual results", "profit", "loss"],
    "dividend": ["dividend", "cash distribution"],
    "contract": ["contract", "agreement", "award", "project"],
    "guidance": ["guidance", "forecast", "outlook"],
    "management": ["ceo", "cfo", "chairman", "board", "resigns", "appoints"],
    "regulatory": ["regulatory", "cma", "approval", "license", "suspension", "fine"],
    "commodity": ["oil", "gold", "brent", "commodity"],
    "macro": ["inflation", "fed", "interest rate", "sama", "gdp", "war", "pandemic"],
}

@dataclass
class AggregateSignalResult:
    ticker: str
    as_of: str
    signal: str
    score: float
    probability_up: float
    items_used: int
    latest_item_at: Optional[str]
    used_fallback: bool
    fallback_reason: Optional[str]
    item_window_start: Optional[str]
    item_window_end: Optional[str]
    top_drivers: List[Dict[str, Any]]
    explanation: str
    macro_regime: float = 0.0
    macro_dampener: float = 0.0
    source_summary: Dict[str, int] = None


def classify_event_type(text: str) -> str:
    t = (text or "").lower()
    for event_type, kws in EVENT_MAP.items():
        if any(k in t for k in kws):
            return event_type
    return "general"


def keyword_sentiment(text: str) -> float:
    t = (text or "").lower()
    pos = sum(1 for term in POSITIVE_TERMS if term in t)
    neg = sum(1 for term in NEGATIVE_TERMS if term in t)
    base = (pos - neg) / max(pos + neg, 1)
    macro = macro_score_from_text(t)
    return max(min(base + macro * 0.5, 1.0), -1.0)


def _candidate_news_paths() -> List[Path]:
    return [
        DATA_FILES["ingested_news_parquet"],
        DATA_FILES["ingested_news_csv"],
        DATA_FILES["sample_news"],
    ]


def load_news_items() -> pd.DataFrame:
    frame = pd.DataFrame()
    for path in _candidate_news_paths():
        if not path.exists():
            continue
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
        else:
            frame = pd.read_csv(path)
        if not frame.empty:
            break
    if frame.empty:
        return frame

    frame = frame.copy()
    if "published_at" not in frame.columns:
        if "date" in frame.columns:
            frame["published_at"] = frame["date"]
        else:
            frame["published_at"] = pd.Timestamp.utcnow().date().isoformat()
    if "headline" not in frame.columns and "text" in frame.columns:
        frame["headline"] = frame["text"]
    if "item_type" not in frame.columns:
        frame["item_type"] = "news"
    frame["published_at"] = pd.to_datetime(frame["published_at"], errors="coerce", utc=True)
    frame["ticker"] = frame["ticker"].astype(str)
    frame = frame.dropna(subset=["published_at", "ticker", "headline"])
    return frame.sort_values("published_at", ascending=False)


def select_recent_items(frame: pd.DataFrame, ticker: str, lookback_days: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    now = pd.Timestamp.utcnow().tz_localize("UTC") if pd.Timestamp.utcnow().tzinfo is None else pd.Timestamp.utcnow().tz_convert("UTC")
    floor = now - pd.Timedelta(days=lookback_days)
    sub = frame[(frame["ticker"] == str(ticker)) & (frame["published_at"] >= floor) & (frame["published_at"] <= now)].copy()
    return sub.sort_values("published_at", ascending=False)


def _recency_weight(published_at: pd.Timestamp) -> float:
    now = pd.Timestamp.utcnow().tz_localize("UTC") if pd.Timestamp.utcnow().tzinfo is None else pd.Timestamp.utcnow().tz_convert("UTC")
    age_hours = max((now - published_at).total_seconds() / 3600.0, 0.0)
    return 0.5 ** (age_hours / 36.0)


def build_prediction_rows(frame: pd.DataFrame, predictor, ticker: str, model: str = "hybrid") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if frame.empty:
        return rows
    for item in frame.itertuples(index=False):
        model_pred = predictor.predict_single(text=str(item.headline), ticker=str(ticker), model=model, event_date=str(item.published_at.date()))
        event_type = classify_event_type(str(item.headline))
        rows.append({
            "ticker": str(ticker),
            "headline": str(item.headline),
            "published_at": pd.Timestamp(item.published_at).isoformat(),
            "item_type": getattr(item, "item_type", "news"),
            "event_type": event_type,
            "probability_up": model_pred["probability_up"],
            "signal": model_pred["signal"],
            "confidence": model_pred["confidence"],
            "source": getattr(item, "provider", getattr(item, "data_source", "internal")),
        })
    return rows


def aggregate_directional_signal(predictions: List[Dict[str, Any]], ticker: str, used_fallback: bool = False, fallback_reason: Optional[str] = None) -> AggregateSignalResult:
    if not predictions:
        return AggregateSignalResult(
            ticker=str(ticker), as_of=datetime.utcnow().date().isoformat(), signal="NO_DATA", score=0.0,
            probability_up=0.5, items_used=0, latest_item_at=None, used_fallback=used_fallback,
            fallback_reason=fallback_reason, item_window_start=None, item_window_end=None, top_drivers=[],
            explanation="No recent company news or announcements were available.", source_summary={}
        )

    weighted_sum = 0.0
    weight_total = 0.0
    macro_negative = 0.0
    top_drivers: List[Dict[str, Any]] = []
    source_summary: Dict[str, int] = {}

    published_values = []
    for row in predictions:
        published_at = pd.to_datetime(row["published_at"], utc=True)
        published_values.append(published_at)
        recency = _recency_weight(published_at)
        importance = EVENT_IMPORTANCE.get(row.get("event_type", "general"), 1.0)
        source_weight = 1.20 if row.get("item_type") == "announcement" else 1.0
        prob_up = float(row.get("probability_up", 0.5))
        centered = (prob_up - 0.5) * 2.0
        weight = recency * importance * source_weight
        weighted_sum += centered * weight
        weight_total += weight
        if row.get("event_type") in {"macro", "commodity"} and centered < 0:
            macro_negative += abs(centered) * weight
        source = str(row.get("source", "internal"))
        source_summary[source] = source_summary.get(source, 0) + 1
        top_drivers.append({
            "headline": row["headline"],
            "direction": "UP" if prob_up >= 0.55 else ("DOWN" if prob_up <= 0.45 else "NEUTRAL"),
            "weight": round(weight, 4),
            "category": row.get("event_type", "general"),
            "published_at": row["published_at"],
            "source": source,
        })

    score = weighted_sum / max(weight_total, 1e-9)
    macro_dampener = min(macro_negative / max(weight_total, 1.0), 0.4)
    if score > 0:
        score *= (1.0 - macro_dampener)
    probability_up = max(min(0.5 + score / 2.0, 0.98), 0.02)
    if probability_up >= settings.hold_band_high:
        signal = "BULLISH"
    elif probability_up <= settings.hold_band_low:
        signal = "BEARISH"
    else:
        signal = "NEUTRAL"

    top_drivers = sorted(top_drivers, key=lambda x: x["weight"], reverse=True)[:5]
    latest_item_at = max(published_values).isoformat() if published_values else None
    earliest_item_at = min(published_values).isoformat() if published_values else None
    explanation = (
        f"{signal} based on {len(predictions)} recent item(s). "
        f"Latest usable item date: {latest_item_at[:10] if latest_item_at else 'n/a'}. "
        f"Fallback used: {'yes' if used_fallback else 'no'}."
    )
    return AggregateSignalResult(
        ticker=str(ticker),
        as_of=datetime.utcnow().date().isoformat(),
        signal=signal,
        score=round(score, 4),
        probability_up=round(probability_up, 4),
        items_used=len(predictions),
        latest_item_at=latest_item_at,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
        item_window_start=earliest_item_at,
        item_window_end=latest_item_at,
        top_drivers=top_drivers,
        explanation=explanation,
        macro_regime=round(-macro_dampener, 4),
        macro_dampener=round(macro_dampener, 4),
        source_summary=source_summary,
    )
