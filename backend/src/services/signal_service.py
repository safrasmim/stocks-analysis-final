from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .dashboard_service import load_news, load_ohlc, load_ticker_registry
from .global_macro_news_service import build_macro_regime

BASE_DIR = Path(__file__).resolve().parents[2]


SECTOR_SENSITIVITY = {
    "Banking": {"rate_cut": 0.25, "rate_hike": -0.15, "war": -0.10, "pandemic": -0.20, "oil_rally": -0.05, "oil_plunge": 0.00},
    "Insurance": {"rate_cut": 0.05, "rate_hike": 0.05, "war": -0.10, "pandemic": -0.10, "oil_rally": -0.05, "oil_plunge": 0.00},
    "Energy": {"rate_cut": 0.00, "rate_hike": 0.00, "war": 0.10, "pandemic": -0.15, "oil_rally": 0.35, "oil_plunge": -0.35},
    "Materials": {"rate_cut": 0.05, "rate_hike": -0.10, "war": -0.10, "pandemic": -0.20, "oil_rally": -0.05, "oil_plunge": 0.05},
    "Telecom": {"rate_cut": 0.20, "rate_hike": -0.20, "war": -0.10, "pandemic": 0.05, "oil_rally": -0.05, "oil_plunge": 0.02},
    "Consumer": {"rate_cut": 0.25, "rate_hike": -0.30, "war": -0.20, "pandemic": -0.25, "oil_rally": -0.10, "oil_plunge": 0.10},
    "Healthcare": {"rate_cut": 0.05, "rate_hike": -0.05, "war": -0.05, "pandemic": 0.15, "oil_rally": 0.00, "oil_plunge": 0.00},
    "Software": {"rate_cut": 0.20, "rate_hike": -0.25, "war": -0.15, "pandemic": 0.10, "oil_rally": -0.05, "oil_plunge": 0.00},
    "General": {"rate_cut": 0.05, "rate_hike": -0.05, "war": -0.10, "pandemic": -0.10, "oil_rally": 0.00, "oil_plunge": 0.00},
}

MACRO_PATTERNS = {
    "war": ["war", "invasion", "geopolitical", "missile", "military", "conflict"],
    "pandemic": ["pandemic", "covid", "coronavirus", "lockdown", "outbreak"],
    "rate_cut": ["rate cut", "rates cut", "fed cut", "interest rate cut", "policy easing"],
    "rate_hike": ["rate hike", "rates hike", "fed hike", "interest rate hike", "tightening"],
    "oil_rally": ["oil rises", "oil rose", "oil rally", "crude rises", "higher oil", "brent rises"],
    "oil_plunge": ["oil falls", "oil fell", "oil plunge", "crude falls", "lower oil", "brent falls"],
}

POS_WORDS = {
    "profit", "growth", "increase", "surge", "gain", "rise", "strong", "record",
    "beat", "exceed", "positive", "up", "rally", "boost", "upgrade", "dividend",
    "expand", "success", "high", "award", "approval", "approved", "contract"
}
NEG_WORDS = {
    "loss", "decline", "decrease", "fall", "drop", "weak", "miss", "below",
    "negative", "concern", "risk", "down", "hike", "plunge", "downgrade",
    "resign", "probe", "impairment", "delay", "fine", "lawsuit"
}


def detect_macro_events(text: str) -> List[str]:
    t = (text or "").lower()
    out = []
    for event, kws in MACRO_PATTERNS.items():
        if any(k in t for k in kws):
            out.append(event)
    return out


def simple_text_score(text: str) -> float:
    t = (text or "").lower()
    words = t.split()
    pos = sum(1 for w in words if w in POS_WORDS)
    neg = sum(1 for w in words if w in NEG_WORDS)
    total = max(pos + neg, 1)
    return float((pos - neg) / total)


def company_score(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0

    scores = []
    for _, row in df.iterrows():
        title = str(row.get("title") or row.get("headline") or row.get("text") or "")
        score = simple_text_score(title)

        if str(row.get("item_type", "")).lower() == "announcement":
            score *= 1.2

        scores.append(score)

    if not scores:
        return 0.0
    return float(np.clip(np.mean(scores), -1.0, 1.0))


def macro_regime_for_sector(sector: str, macro_news_df: pd.DataFrame) -> Dict[str, Any]:
    sector = sector or "General"
    weights = SECTOR_SENSITIVITY.get(sector, SECTOR_SENSITIVITY["General"])

    events = []
    for _, row in macro_news_df.iterrows():
        txt = str(row.get("title") or row.get("headline") or row.get("text") or "")
        events.extend(detect_macro_events(txt))

    uniq_events = []
    for e in events:
        if e not in uniq_events:
            uniq_events.append(e)

    score = sum(weights.get(e, 0.0) for e in uniq_events)
    score = float(np.clip(score, -1.0, 1.0))

    if score >= 0.2:
        bias = "BULLISH"
    elif score <= -0.2:
        bias = "BEARISH"
    else:
        bias = "MIXED"

    latest_macro_date = None
    for c in ["published_at", "datetime", "created_at", "date"]:
        if c in macro_news_df.columns and not macro_news_df.empty:
            mx = macro_news_df[c].max()
            if pd.notna(mx):
                latest_macro_date = mx.date().isoformat()
                break

    return {
        "bias": bias,
        "score": score,
        "confidence": min(abs(score) * 1.25, 0.9),
        "events": uniq_events,
        "latest_macro_date": latest_macro_date,
    }


def ohlc_context(ticker: str, ohlc: pd.DataFrame) -> Dict[str, Any]:
    tdf = ohlc[ohlc["ticker"] == str(ticker)].sort_values("date").copy()
    if tdf.empty:
        return {
            "as_of": None,
            "close": None,
            "return_1d": 0.0,
            "return_5d": 0.0,
            "volatility": 0.0,
            "trend_score": 0.0,
            "used_as_fallback": False,
        }

    tdf["ret_1d"] = tdf["close"].pct_change()
    tdf["ret_5d"] = tdf["close"].pct_change(5)
    last = tdf.iloc[-1]

    volatility = float(tdf["ret_1d"].tail(10).std()) if "ret_1d" in tdf.columns else 0.0
    trend_score = float(np.clip((_nz(last.get("ret_1d")) * 0.6 + _nz(last.get("ret_5d")) * 0.4) * 10, -1.0, 1.0))

    return {
        "as_of": last["date"].date().isoformat() if pd.notna(last["date"]) else None,
        "close": _nz(last.get("close"), none_if_nan=True),
        "return_1d": _nz(last.get("ret_1d")),
        "return_5d": _nz(last.get("ret_5d")),
        "volatility": volatility if not np.isnan(volatility) else 0.0,
        "trend_score": trend_score,
        "used_as_fallback": False,
    }


def _nz(v, none_if_nan: bool = False):
    try:
        if pd.isna(v):
            return None if none_if_nan else 0.0
        return float(v)
    except Exception:
        return None if none_if_nan else 0.0


def _normalize_signal(score: float) -> str:
    if score >= 0.2:
        return "BULLISH"
    if score <= -0.2:
        return "BEARISH"
    return "HOLD"


def _confidence_from_score(score: float) -> float:
    return float(min(0.95, max(0.5, abs(score) + 0.45)))


def _latest_company_date(df: pd.DataFrame) -> str | None:
    if df.empty:
        return None
    for c in ["published_at", "datetime", "created_at", "date"]:
        if c in df.columns:
            mx = df[c].max()
            if pd.notna(mx):
                return mx.date().isoformat()
    return None


def live_signal_for_ticker(ticker: str) -> Dict[str, Any]:
    registry = load_ticker_registry()
    meta = registry.get(str(ticker), {"name": ticker, "sector": "General", "description": ""})
    sector = meta.get("sector", "General")

    ohlc = load_ohlc()
    news = load_news()

    company_df = news[news["ticker"] == str(ticker)].copy() if not news.empty else pd.DataFrame()

    # macro_candidates = news.copy() if not news.empty else pd.DataFrame()
    # if not macro_candidates.empty:
        # mask = []
        # for _, row in macro_candidates.iterrows():
            # txt = str(row.get("title") or row.get("headline") or row.get("text") or "")
            # mask.append(bool(detect_macro_events(txt)))
        # macro_candidates = macro_candidates[pd.Series(mask, index=macro_candidates.index)]

    # macro = macro_regime_for_sector(sector, macro_candidates)
    
    macro = build_macro_regime(sector)
     
    company = company_score(company_df)
    ohlc_ctx = ohlc_context(str(ticker), ohlc)

    has_company = not company_df.empty
    has_macro = abs(macro["score"]) > 0.01
    has_ohlc = ohlc_ctx["as_of"] is not None

    if has_macro and has_company:
        final_score = 0.45 * macro["score"] + 0.40 * company + 0.15 * ohlc_ctx["trend_score"]
        driver = "macro_plus_company"
        fallback_active = False
    elif has_company:
        final_score = 0.10 * macro["score"] + 0.60 * company + 0.30 * ohlc_ctx["trend_score"]
        driver = "company_only" if not has_macro else "company_plus_context"
        fallback_active = False
    elif has_macro and has_ohlc:
        final_score = 0.60 * macro["score"] + 0.40 * ohlc_ctx["trend_score"]
        driver = "macro_plus_ohlc"
        fallback_active = True
        ohlc_ctx["used_as_fallback"] = True
    elif has_ohlc:
        final_score = 1.00 * ohlc_ctx["trend_score"]
        driver = "ohlc_fallback"
        fallback_active = True
        ohlc_ctx["used_as_fallback"] = True
    else:
        final_score = 0.0
        driver = "no_data"
        fallback_active = True

    signal = _normalize_signal(final_score)
    confidence = _confidence_from_score(final_score)

    latest_item_date = _latest_company_date(company_df)
    items_used = int(len(company_df))

    evidence = []
    if not company_df.empty:
        for _, row in company_df.sort_values(
            by=[c for c in ["published_at", "datetime", "created_at", "date"] if c in company_df.columns][0],
            ascending=False,
        ).head(5).iterrows():
            title = str(row.get("title") or row.get("headline") or row.get("text") or "")[:180]
            dt = None
            for c in ["published_at", "datetime", "created_at", "date"]:
                if c in row and pd.notna(row[c]):
                    dt = pd.to_datetime(row[c]).date().isoformat()
                    break
            evidence.append(
                {
                    "type": str(row.get("item_type", "news")),
                    "date": dt,
                    "title": title,
                }
            )

    reason_summary = []
    if has_macro:
        reason_summary.append(f"Macro regime is {macro['bias'].lower()} for {sector.lower()} based on {', '.join(macro['events']) or 'recent macro news'}.")
    if has_company:
        reason_summary.append("Company-specific announcements/news contributed to the final score.")
    if has_ohlc:
        reason_summary.append("OHLC technical context was used for confirmation or fallback.")
    if not has_company:
        reason_summary.append("No fresh company-specific text was available.")
    if not has_ohlc and not has_company and not has_macro:
        reason_summary.append("Ticker has not been fully onboarded yet.")

    return {
        "ticker": str(ticker),
        "name": meta.get("name", str(ticker)),
        "sector": sector,
        "description": meta.get("description", ""),
        "signal": "NO_DATA" if driver == "no_data" else signal,
        "score": float(np.clip(final_score, -1.0, 1.0)),
        "confidence": confidence,
        "as_of": ohlc_ctx["as_of"] or latest_item_date,
        "latest_item_date": latest_item_date,
        "items_used": items_used,
        "fallback_active": fallback_active,
        "driver": driver,
        "macro_regime": macro,
        "company_evidence": {
            "company_score": company,
            "announcement_count": int((company_df["item_type"] == "announcement").sum()) if not company_df.empty else 0,
            "news_count": int((company_df["item_type"] == "news").sum()) if not company_df.empty else 0,
        },
        "ohlc_context": ohlc_ctx,
        "evidence": evidence,
        "reason_summary": reason_summary,
        "status_reason": _status_reason(driver, has_company, has_ohlc),
    }


def _status_reason(driver: str, has_company: bool, has_ohlc: bool) -> str:
    if driver == "no_data":
        return "Ticker added but no OHLC or text evidence available yet."
    if driver == "ohlc_fallback":
        return "No fresh macro/company text; OHLC-only fallback used."
    if driver == "macro_plus_ohlc":
        return "No fresh company text; macro regime and OHLC were used."
    if not has_company and has_ohlc:
        return "OHLC available, no linked company evidence."
    return "Signal generated normally."