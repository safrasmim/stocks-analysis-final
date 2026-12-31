from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from .production.api import require_api_key


# Hybrid signal engine from the local working copy (news first, then the latest
# earlier-dated item, then OHLC only), served under /hybrid next to the
# leakage-safe research and production APIs. Its signals are heuristic: the
# validation study (src/research) is what measures whether any of them predict.
router = APIRouter(prefix="/hybrid", tags=["Hybrid signal engine"])


# =========================================================
# Paths
# =========================================================
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
INGESTED_DIR = DATA_DIR / "ingested"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "evaluation"
MODELS_DIR = BASE_DIR / "models"
REGISTRY_DIR = DATA_DIR / "registry"
REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

REGISTRY_FILE = REGISTRY_DIR / "ticker_registry.json"


# =========================================================
# Defaults / Registry
# =========================================================
# The default universe is the one the data scripts download (config.TICKERS), so
# every default ticker has prices and news once the fetch scripts have run.
_SECTOR_ALIAS = {"Petrochemicals": "Materials", "Mining": "Materials",
                 "Telecommunications": "Telecom", "Financial Services": "Banking"}
try:
    from .universe import load_universe as _load_universe
    _CONFIG_TICKERS = _load_universe()
except Exception:
    _CONFIG_TICKERS = {}
DEFAULT_TICKERS = {
    code: {"name": info.get("name", code),
           "sector": _SECTOR_ALIAS.get(info.get("sector", "General"), info.get("sector", "General")),
           "description": info.get("description", "")}
    for code, info in _CONFIG_TICKERS.items()
} or {
    "1120": {"name": "Al Rajhi Bank", "sector": "Banking", "description": ""},
    "2010": {"name": "SABIC", "sector": "Materials", "description": ""},
    "2222": {"name": "Saudi Aramco", "sector": "Energy", "description": ""},
    "7010": {"name": "STC", "sector": "Telecom", "description": ""},
}

# Evidence ageing: company items lose half their weight every HALF_LIFE_DAYS,
# and items older than MAX_ITEM_AGE_DAYS are ignored, so a signal reflects
# recent disclosures rather than the average of every headline since 2022.
HALF_LIFE_DAYS = 3.0
MAX_ITEM_AGE_DAYS = 30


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
    "war": ["war", "invasion", "missile", "military", "conflict", "geopolitical"],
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


# =========================================================
# Models
# =========================================================
class AddTickerRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    ticker: str = Field(..., description="Ticker code", pattern=r"^\d{4}$")
    name: str
    sector: str
    description: str = ""
    start_date: str = Field("2022-01-01", pattern=r"^\d{4}-\d{2}-\d{2}$")
    include_global_news: bool = True
    retrain_after: bool = True


class AddMacroNewsRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    title: str
    source: str
    published_at: Optional[str] = None
    text: Optional[str] = None


# =========================================================
# Helpers
# =========================================================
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
        base = registry.get(str(ticker), {})
        # Names and sectors of the configured universe win over the saved overlay,
        # which may hold old labels (e.g. 4110 saved as Tawuniya; it is Batic).
        registry[str(ticker)] = {**meta, **{k: v for k, v in base.items() if k in ("name", "sector", "description")}}
    return registry


def save_ticker_registry(registry: Dict[str, Dict[str, Any]]) -> None:
    REGISTRY_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8")


_CACHE: Dict[str, Any] = {}


def _cached(key: str, paths, build):
    """Rebuild a loaded table only when one of its source files changes, so a
    dashboard refresh does not re-read and re-adjust every price file for each
    of a dozen stocks (that made the hybrid tab time out)."""
    stamp = tuple((str(p), p.stat().st_mtime) if p.exists() else (str(p), None) for p in paths)
    hit = _CACHE.get(key)
    if hit and hit[0] == stamp:
        return hit[1].copy()
    val = build()
    _CACHE[key] = (stamp, val)
    return val.copy()


def load_ohlc() -> pd.DataFrame:
    return _cached("ohlc", [PROCESSED_DIR / "ohlc_tdwl.csv", DATA_DIR / "stock_prices_full.csv",
                            DATA_DIR / "stock_prices.csv"], _load_ohlc_uncached)


def _load_ohlc_uncached() -> pd.DataFrame:
    """Mubasher OHLC if present, otherwise the Yahoo price files, always with
    lower-case columns and a string ticker, so a fresh install without the
    Mubasher download still serves price-only signals instead of failing."""
    cols = ["date", "ticker", "open", "high", "low", "close", "volume"]
    for path in (PROCESSED_DIR / "ohlc_tdwl.csv", DATA_DIR / "stock_prices_full.csv", DATA_DIR / "stock_prices.csv"):
        if not path.exists():
            continue
        if path.name == "ohlc_tdwl.csv":
            # Mubasher bars are unadjusted; reuse the study's corporate-action adjustment.
            from .research.adapters import mubasher_ohlc_to_prices
            df = mubasher_ohlc_to_prices(path)
        else:
            df = pd.read_csv(path)
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "date" not in df.columns or "ticker" not in df.columns or "close" not in df.columns:
            continue
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["ticker"] = df["ticker"].astype(str).str.replace(r"\.SR$", "", regex=True)
        return df.dropna(subset=["date", "close"])
    return pd.DataFrame(columns=cols)


def load_news() -> pd.DataFrame:
    return _cached("news", [INGESTED_DIR / "tdwl_news_announcements.parquet"], _load_news_uncached)


def _load_news_uncached() -> pd.DataFrame:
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


def latest_market_date(ohlc: pd.DataFrame) -> Optional[str]:
    if ohlc.empty or "date" not in ohlc.columns:
        return None
    dt = ohlc["date"].max()
    return None if pd.isna(dt) else dt.date().isoformat()


def detect_macro_events(text: str) -> List[str]:
    t = (text or "").lower()
    found = []
    for event, kws in MACRO_PATTERNS.items():
        if any(k in t for k in kws):
            found.append(event)
    return found


def simple_text_score(text: str) -> float:
    import re
    words = re.findall(r"[a-z]+", (text or "").lower())
    pos = sum(1 for w in words if w in POS_WORDS)
    neg = sum(1 for w in words if w in NEG_WORDS)
    total = max(pos + neg, 1)
    return float((pos - neg) / total)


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


def _latest_company_date(df: pd.DataFrame) -> Optional[str]:
    if df.empty:
        return None
    for c in ["published_at", "datetime", "created_at", "date"]:
        if c in df.columns:
            mx = df[c].max()
            if pd.notna(mx):
                return mx.date().isoformat()
    return None


def _item_time(df: pd.DataFrame) -> pd.Series:
    for c in ["published_at", "datetime", "created_at", "date"]:
        if c in df.columns:
            t = pd.to_datetime(df[c], errors="coerce", utc=True)
            return t.dt.tz_convert(None)
    return pd.Series(pd.NaT, index=df.index)


def company_evidence(df: pd.DataFrame, as_of: Optional[pd.Timestamp]) -> Dict[str, Any]:
    """Recency-weighted tone of a company's items up to the as-of date.

    Only items published on or before the as-of date count (no look-ahead).
    Weight halves every HALF_LIFE_DAYS; items older than MAX_ITEM_AGE_DAYS are
    dropped. `fresh` is True when an item is from the last trading day or two;
    otherwise the score rests on an earlier-dated item and says so.
    """
    empty = {"score": 0.0, "items_in_window": 0, "fresh": False, "newest_age_days": None, "used": pd.DataFrame()}
    if df.empty:
        return empty
    ref = as_of if as_of is not None else pd.Timestamp.utcnow().tz_localize(None)
    ref = pd.Timestamp(ref).normalize() + pd.Timedelta(days=1)  # include items of the as-of day
    t = _item_time(df)
    age = (ref - t).dt.total_seconds() / 86400.0
    keep = t.notna() & (age >= 0) & (age <= MAX_ITEM_AGE_DAYS)
    use = df[keep].copy()
    if use.empty:
        return empty
    use["_age"] = age[keep]
    scores, weights = [], []
    for _, row in use.iterrows():
        title = str(row.get("title") or row.get("headline") or row.get("text") or "")
        sc = simple_text_score(title)
        if str(row.get("item_type", "")).lower() == "announcement":
            sc *= 1.2
        scores.append(sc)
        weights.append(0.5 ** (row["_age"] / HALF_LIFE_DAYS))
    w = pd.Series(weights)
    score = float((pd.Series(scores) * w).sum() / max(w.sum(), 1e-9))
    # Shrink towards zero when all evidence is old: the total weight of one
    # same-day item is ~1, a 9-day-old item contributes ~0.1.
    score *= float(min(1.0, w.sum()))
    newest = float(use["_age"].min())
    return {"score": max(-1.0, min(1.0, score)), "items_in_window": int(len(use)),
            "fresh": newest <= 2.0, "newest_age_days": round(newest, 1), "used": use}


def company_score(df: pd.DataFrame) -> float:
    return company_evidence(df, None)["score"]


def build_macro_regime(sector: str) -> Dict[str, Any]:
    news = load_news()
    if news.empty:
        return {
            "bias": "UNKNOWN",
            "score": 0.0,
            "confidence": 0.0,
            "events": [],
            "latest_macro_date": None,
            "headlines_used": [],
        }

    mask = []
    for _, row in news.iterrows():
        txt = str(row.get("title") or row.get("headline") or row.get("text") or "")
        mask.append(bool(detect_macro_events(txt)))
    macro_df = news[pd.Series(mask, index=news.index)].copy()

    if macro_df.empty:
        return {
            "bias": "UNKNOWN",
            "score": 0.0,
            "confidence": 0.0,
            "events": [],
            "latest_macro_date": None,
            "headlines_used": [],
        }

    weights = SECTOR_SENSITIVITY.get(sector or "General", SECTOR_SENSITIVITY["General"])
    all_events = []
    headlines = []

    sort_col = None
    for c in ["published_at", "datetime", "created_at", "date"]:
        if c in macro_df.columns:
            sort_col = c
            break

    if sort_col:
        macro_df = macro_df.sort_values(sort_col, ascending=False)

    for _, row in macro_df.head(12).iterrows():
        txt = str(row.get("title") or row.get("headline") or row.get("text") or "")
        events = detect_macro_events(txt)
        for e in events:
            if e not in all_events:
                all_events.append(e)

        headlines.append(
            {
                "title": txt[:180],
                "source": str(row.get("source", row.get("item_type", "macro"))),
                "date": pd.to_datetime(row[sort_col]).date().isoformat() if sort_col and pd.notna(row.get(sort_col)) else None,
                "events": events,
            }
        )

    score = float(sum(weights.get(e, 0.0) for e in all_events))
    score = float(max(-1.0, min(1.0, score)))

    if score >= 0.2:
        bias = "BULLISH"
    elif score <= -0.2:
        bias = "BEARISH"
    else:
        bias = "MIXED"

    latest_macro_date = None
    if sort_col and not macro_df.empty and pd.notna(macro_df.iloc[0][sort_col]):
        latest_macro_date = pd.to_datetime(macro_df.iloc[0][sort_col]).date().isoformat()

    return {
        "bias": bias,
        "score": score,
        "confidence": min(0.9, abs(score) + 0.35),
        "events": all_events,
        "latest_macro_date": latest_macro_date,
        "headlines_used": headlines[:5],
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

    volatility = float(tdf["ret_1d"].tail(20).std())
    if not np.isfinite(volatility) or volatility <= 0:
        volatility = 0.0
    # The validation study (Chapter 5) found short-term reversal to be the only
    # price pattern with out-of-sample skill, so a large up-day scored against
    # its own recent volatility points down, and vice versa. tanh keeps it in
    # [-1, 1]; a 2-sigma day gives about -0.76.
    z1 = _nz(last.get("ret_1d")) / volatility if volatility > 0 else 0.0
    trend_score = float(-np.tanh(z1 / 2.0))

    return {
        "as_of": last["date"].date().isoformat() if pd.notna(last["date"]) else None,
        "close": _nz(last.get("close"), none_if_nan=True),
        "return_1d": _nz(last.get("ret_1d")),
        "return_5d": _nz(last.get("ret_5d")),
        "volatility": volatility if not pd.isna(volatility) else 0.0,
        "trend_score": trend_score,
        "price_rule": "short-term reversal, scaled by 20-day volatility",
        "used_as_fallback": False,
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


def live_signal_for_ticker(ticker: str) -> Dict[str, Any]:
    registry = load_ticker_registry()
    meta = registry.get(str(ticker), {"name": ticker, "sector": "General", "description": ""})
    sector = meta.get("sector", "General")

    ohlc = load_ohlc()
    news = load_news()

    all_company = news[news["ticker"] == str(ticker)].copy() if not news.empty else pd.DataFrame()
    macro = build_macro_regime(sector)
    ohlc_ctx = ohlc_context(str(ticker), ohlc)
    as_of = pd.Timestamp(ohlc_ctx["as_of"]) if ohlc_ctx["as_of"] else None
    ev = company_evidence(all_company, as_of)
    company = ev["score"]
    company_df = ev["used"].drop(columns=["_age"], errors="ignore") if ev["items_in_window"] else pd.DataFrame()

    has_company = ev["items_in_window"] > 0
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
        # Price alone gets a smaller weight: the reversal is real but does not
        # cover trading costs on the long sample (thesis Section 5.2).
        final_score = 0.60 * ohlc_ctx["trend_score"]
        driver = "ohlc_fallback"
        fallback_active = True
        ohlc_ctx["used_as_fallback"] = True
    else:
        final_score = 0.0
        driver = "no_data"
        fallback_active = True

    signal = "NO_DATA" if driver == "no_data" else _normalize_signal(final_score)
    confidence = _confidence_from_score(final_score)

    latest_item_date = _latest_company_date(company_df)
    items_used = int(len(company_df))

    evidence = []
    if not company_df.empty:
        sort_col = next((c for c in ["published_at", "datetime", "created_at", "date"] if c in company_df.columns), None)
        if sort_col:
            company_df = company_df.sort_values(sort_col, ascending=False)
        for _, row in company_df.head(5).iterrows():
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
    if has_company and ev["fresh"]:
        reason_summary.append("Fresh company announcements/news contributed to the final score.")
    elif has_company:
        reason_summary.append(f"No same-day company item; the newest is {ev['newest_age_days']} days old and is down-weighted.")
    if has_ohlc:
        reason_summary.append("OHLC technical context was used for confirmation or fallback.")
    if not has_company:
        reason_summary.append(f"No company item in the last {MAX_ITEM_AGE_DAYS} days.")
    if not has_ohlc and not has_company and not has_macro:
        reason_summary.append("Ticker has not been fully onboarded yet.")

    return {
        "ticker": str(ticker),
        "name": meta.get("name", str(ticker)),
        "sector": sector,
        "description": meta.get("description", ""),
        "signal": signal,
        "score": float(max(-1.0, min(1.0, final_score))),
        "confidence": confidence,
        "as_of": ohlc_ctx["as_of"] or latest_item_date,
        "latest_item_date": latest_item_date,
        "items_used": items_used,
        "fallback_active": fallback_active,
        "driver": driver,
        "macro_regime": macro,
        "company_evidence": {
            "company_score": company,
            "items_in_window": ev["items_in_window"],
            "fresh": ev["fresh"],
            "newest_item_age_days": ev["newest_age_days"],
            "half_life_days": HALF_LIFE_DAYS,
            "announcement_count": int((company_df["item_type"] == "announcement").sum()) if not company_df.empty else 0,
            "news_count": int((company_df["item_type"] == "news").sum()) if not company_df.empty else 0,
        },
        "ohlc_context": ohlc_ctx,
        "evidence": evidence,
        "reason_summary": reason_summary,
        "status_reason": _status_reason(driver, has_company, has_ohlc),
    }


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
            news_ready = bool((t_news["item_type"] == "news").any())
            announcements_ready = bool((t_news["item_type"] == "announcement").any())
            latest_item_date = _latest_company_date(t_news)

        ohlc_ready = bool(not t_ohlc.empty)
        trained = bool(ohlc_ready and (news_ready or announcements_ready))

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
                "ticker": str(ticker),
                "name": str(meta.get("name", ticker)),
                "sector": str(meta.get("sector", "General")),
                "description": str(meta.get("description", "")),
                "ohlc_ready": bool(ohlc_ready),
                "news_ready": bool(news_ready),
                "announcements_ready": bool(announcements_ready),
                "trained": bool(trained),
                "status": str(status),
                "reason": str(reason),
                "latest_item_date": str(latest_item_date) if latest_item_date else None,
            }
        )

    return sorted(out, key=lambda x: x["ticker"])


def dashboard_summary() -> Dict[str, Any]:
    statuses = compute_ticker_statuses()
    ohlc = load_ohlc()
    metrics_payload = model_metrics()

    active_model_name = metrics_payload.get("active_model", "xgboost")
    active_metrics = None

    for m in metrics_payload.get("models", []):
        if str(m.get("name", "")).lower() == str(active_model_name).lower():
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
            "name": active_model_name,
            "feature_mode": metrics_payload.get("feature_mode", "inline"),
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


def append_global_macro_item(
    title: str,
    source: str,
    published_at: Optional[str] = None,
    text: Optional[str] = None,
):
    path = INGESTED_DIR / "global_macro_news.parquet"
    row = pd.DataFrame([{
        "title": title,
        "headline": title,
        "text": text or title,
        "source": source,
        "published_at": published_at,
        "source_type": "macro",
    }])

    if "published_at" in row.columns:
        row["published_at"] = pd.to_datetime(row["published_at"], errors="coerce")

    if path.exists():
        existing = pd.read_parquet(path)
        combined = pd.concat([existing, row], ignore_index=True)
    else:
        combined = row

    combined["dedupe_key"] = (
        combined["title"].fillna("").astype(str).str.lower().str.strip() + "|"
        + combined["source"].fillna("").astype(str).str.lower().str.strip()
    )
    combined = combined.drop_duplicates(subset=["dedupe_key"]).drop(columns=["dedupe_key"])
    combined.to_parquet(path, index=False)

    return {"ok": True, "rows": int(len(combined))}


def _run_onboarding_pipeline(ticker: str, start_date: str, retrain_after: bool):
    backend_dir = Path(__file__).resolve().parents[1]
    python_exe = sys.executable

    subprocess.run([python_exe, "scripts/build_sid_map.py"], cwd=backend_dir, check=False)
    subprocess.run([python_exe, "scripts/fetch_mubasher_ohlc.py", "--start", start_date], cwd=backend_dir, check=False)
    subprocess.run([python_exe, "scripts/fetch_tdwl_news_announcements.py", "--start", start_date], cwd=backend_dir, check=False)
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
        cwd=backend_dir,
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
            cwd=backend_dir,
            check=False,
        )
        subprocess.run([python_exe, "scripts/evaluate_all_models.py"], cwd=backend_dir, check=False)


# =========================================================
# Routes
# =========================================================
@router.get("/health")
def health():
    return {"ok": True}


@router.get("/tickers")
def tickers():
    return load_ticker_registry()


@router.get("/tickers/status")
def tickers_status():
    return compute_ticker_statuses()


@router.get("/dashboard/summary")
def get_dashboard_summary():
    return dashboard_summary()


@router.get("/models/metrics")
def model_metrics():
    raw = load_metrics()

    # Case 1: already in desired frontend-ready format
    if isinstance(raw, dict) and "models" in raw:
        return raw

    models = []

    # Case 2: JSON is a list like evaluation_metrics.json
    if isinstance(raw, list):
        for row in raw:
            if isinstance(row, dict):
                models.append(
                    {
                        "name": str(row.get("model", "")).strip().lower().replace(" ", "_"),
                        "display_name": row.get("model", ""),
                        "accuracy": float(row.get("accuracy", 0.0)),
                        "precision": float(row.get("precision", 0.0)),
                        "recall": float(row.get("recall", 0.0)),
                        "f1": float(row.get("f1_score", row.get("f1", 0.0))),
                        "auc": float(row.get("roc_auc", row.get("auc", 0.0))),
                    }
                )

    # Case 3: JSON is a dict keyed by model names
    elif isinstance(raw, dict):
        for name, metrics in raw.items():
            if isinstance(metrics, dict):
                models.append(
                    {
                        "name": str(name).strip().lower().replace(" ", "_"),
                        "display_name": name,
                        "accuracy": float(metrics.get("accuracy", 0.0)),
                        "precision": float(metrics.get("precision", 0.0)),
                        "recall": float(metrics.get("recall", 0.0)),
                        "f1": float(metrics.get("f1_score", metrics.get("f1", 0.0))),
                        "auc": float(metrics.get("roc_auc", metrics.get("auc", 0.0))),
                    }
                )

    # Choose the active model for current thesis/demo setup
    active_model = "xgboost"
    feature_mode = "inline"

    return {
        "active_model": active_model,
        "feature_mode": feature_mode,
        "models": models,
    }

@router.get("/predict/ticker/live")
def predict_ticker_live(ticker: str):
    registry = load_ticker_registry()
    if str(ticker) not in registry:
        raise HTTPException(status_code=404, detail=f"Ticker {ticker} not found in registry")
    return live_signal_for_ticker(str(ticker))


@router.get("/macro/regime")
def macro_regime(sector: str = "General"):
    return build_macro_regime(sector)


@router.post("/macro/news/add", dependencies=[Depends(require_api_key)])
def add_macro_news(req: AddMacroNewsRequest):
    return append_global_macro_item(
        title=req.title,
        source=req.source,
        published_at=req.published_at,
        text=req.text,
    )


@router.post("/tickers/add", dependencies=[Depends(require_api_key)])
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