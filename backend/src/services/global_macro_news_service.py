from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
INGESTED_DIR = DATA_DIR / "ingested"

GLOBAL_MACRO_FILE_PARQUET = INGESTED_DIR / "global_macro_news.parquet"
GLOBAL_MACRO_FILE_CSV = INGESTED_DIR / "global_macro_news.csv"
TDWL_NEWS_FILE = INGESTED_DIR / "tdwl_news_announcements.parquet"


MACRO_PATTERNS = {
    "war": [
        "war", "invasion", "missile", "military", "conflict",
        "geopolitical tension", "geopolitical escalation", "airstrike",
    ],
    "pandemic": [
        "pandemic", "covid", "covid-19", "coronavirus", "lockdown", "outbreak",
    ],
    "rate_cut": [
        "rate cut", "rates cut", "fed cut", "interest rate cut",
        "policy easing", "central bank cut", "monetary easing",
    ],
    "rate_hike": [
        "rate hike", "rates hike", "fed hike", "interest rate hike",
        "tightening", "hawkish", "central bank raises",
    ],
    "oil_rally": [
        "oil rises", "oil rose", "oil rally", "crude rises", "crude rose",
        "higher oil", "brent rises", "supply disruption", "opec+ cut",
    ],
    "oil_plunge": [
        "oil falls", "oil fell", "oil plunge", "crude falls", "crude fell",
        "lower oil", "brent falls", "demand fears",
    ],
    "gold_rally": [
        "gold rises", "gold rose", "gold rally", "higher gold", "safe haven demand",
    ],
    "gold_plunge": [
        "gold falls", "gold fell", "gold plunge", "lower gold", "gold selloff",
    ],
    "inflation_hot": [
        "inflation rises", "inflation surged", "hot inflation", "sticky inflation",
        "higher inflation", "cpi accelerated",
    ],
    "inflation_cooling": [
        "inflation cools", "inflation eased", "cooling inflation",
        "lower inflation", "cpi cooled",
    ],
}


SECTOR_IMPACT = {
    "Banking": {
        "rate_cut": 0.25, "rate_hike": -0.15, "war": -0.10, "pandemic": -0.20,
        "oil_rally": -0.05, "oil_plunge": 0.00, "inflation_hot": -0.10, "inflation_cooling": 0.10,
    },
    "Insurance": {
        "rate_cut": 0.05, "rate_hike": 0.05, "war": -0.10, "pandemic": -0.10,
        "oil_rally": -0.05, "oil_plunge": 0.00, "inflation_hot": -0.05, "inflation_cooling": 0.05,
    },
    "Energy": {
        "rate_cut": 0.00, "rate_hike": 0.00, "war": 0.10, "pandemic": -0.15,
        "oil_rally": 0.35, "oil_plunge": -0.35, "inflation_hot": 0.05, "inflation_cooling": 0.00,
    },
    "Materials": {
        "rate_cut": 0.05, "rate_hike": -0.10, "war": -0.10, "pandemic": -0.20,
        "oil_rally": -0.05, "oil_plunge": 0.05, "inflation_hot": -0.10, "inflation_cooling": 0.05,
    },
    "Telecom": {
        "rate_cut": 0.20, "rate_hike": -0.20, "war": -0.10, "pandemic": 0.05,
        "oil_rally": -0.05, "oil_plunge": 0.02, "inflation_hot": -0.10, "inflation_cooling": 0.10,
    },
    "Consumer": {
        "rate_cut": 0.25, "rate_hike": -0.30, "war": -0.20, "pandemic": -0.25,
        "oil_rally": -0.10, "oil_plunge": 0.10, "inflation_hot": -0.20, "inflation_cooling": 0.15,
    },
    "Healthcare": {
        "rate_cut": 0.05, "rate_hike": -0.05, "war": -0.05, "pandemic": 0.15,
        "oil_rally": 0.00, "oil_plunge": 0.00, "inflation_hot": -0.02, "inflation_cooling": 0.05,
    },
    "Software": {
        "rate_cut": 0.20, "rate_hike": -0.25, "war": -0.15, "pandemic": 0.10,
        "oil_rally": -0.05, "oil_plunge": 0.00, "inflation_hot": -0.15, "inflation_cooling": 0.10,
    },
    "General": {
        "rate_cut": 0.05, "rate_hike": -0.05, "war": -0.10, "pandemic": -0.10,
        "oil_rally": 0.00, "oil_plunge": 0.00, "inflation_hot": -0.05, "inflation_cooling": 0.05,
    },
}


def _read_store() -> pd.DataFrame:
    if GLOBAL_MACRO_FILE_PARQUET.exists():
        df = pd.read_parquet(GLOBAL_MACRO_FILE_PARQUET)
    elif GLOBAL_MACRO_FILE_CSV.exists():
        df = pd.read_csv(GLOBAL_MACRO_FILE_CSV)
    else:
        df = pd.DataFrame()

    if not df.empty:
        for c in ["published_at", "datetime", "created_at", "date"]:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _fallback_from_tdwl() -> pd.DataFrame:
    if not TDWL_NEWS_FILE.exists():
        return pd.DataFrame()

    df = pd.read_parquet(TDWL_NEWS_FILE)
    for c in ["published_at", "datetime", "created_at", "date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    texts = []
    macro_flags = []
    for _, row in df.iterrows():
        txt = str(row.get("title") or row.get("headline") or row.get("text") or "")
        events = detect_macro_events(txt)
        texts.append(txt)
        macro_flags.append(bool(events))

    df = df.copy()
    df["macro_events_detected"] = macro_flags
    df["text_norm"] = texts
    return df[df["macro_events_detected"] == True].copy()


def load_global_macro_news() -> pd.DataFrame:
    df = _read_store()
    if df.empty:
        df = _fallback_from_tdwl()

    if df.empty:
        return df

    if "text_norm" not in df.columns:
        df["text_norm"] = df.apply(
            lambda r: str(r.get("title") or r.get("headline") or r.get("text") or ""),
            axis=1,
        )

    if "source_type" not in df.columns:
        df["source_type"] = "macro"

    return df.reset_index(drop=True)


def detect_macro_events(text: str) -> List[str]:
    t = (text or "").lower()
    found = []
    for event, keywords in MACRO_PATTERNS.items():
        if any(k in t for k in keywords):
            found.append(event)
    return found


def classify_macro_items(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    events_col = []
    score_col = []

    for _, row in out.iterrows():
        txt = str(row.get("text_norm") or row.get("title") or row.get("headline") or row.get("text") or "")
        events = detect_macro_events(txt)
        events_col.append(events)
        score_col.append(macro_base_score(events))

    out["macro_events"] = events_col
    out["macro_score"] = score_col
    out["is_macro_news"] = out["macro_events"].apply(lambda x: int(len(x) > 0))
    return out


def macro_base_score(events: List[str]) -> float:
    score_map = {
        "war": -0.70,
        "pandemic": -0.65,
        "rate_cut": 0.30,
        "rate_hike": -0.30,
        "oil_rally": 0.35,
        "oil_plunge": -0.35,
        "gold_rally": -0.10,
        "gold_plunge": 0.05,
        "inflation_hot": -0.25,
        "inflation_cooling": 0.20,
    }
    score = sum(score_map.get(e, 0.0) for e in events)
    return float(max(-1.0, min(1.0, score)))


def sector_adjusted_macro_score(sector: str, events: List[str]) -> float:
    weights = SECTOR_IMPACT.get(sector or "General", SECTOR_IMPACT["General"])
    score = sum(weights.get(e, 0.0) for e in events)
    return float(max(-1.0, min(1.0, score)))


def build_macro_regime(sector: str) -> Dict[str, Any]:
    df = classify_macro_items(load_global_macro_news())

    if df.empty:
        return {
            "bias": "UNKNOWN",
            "score": 0.0,
            "confidence": 0.0,
            "events": [],
            "latest_macro_date": None,
            "headlines_used": [],
        }

    all_events: List[str] = []
    headlines = []

    sort_col = None
    for c in ["published_at", "datetime", "created_at", "date"]:
        if c in df.columns:
            sort_col = c
            break

    if sort_col:
        df = df.sort_values(sort_col, ascending=False)

    for _, row in df.head(12).iterrows():
        events = row.get("macro_events", [])
        for e in events:
            if e not in all_events:
                all_events.append(e)

        headlines.append(
            {
                "title": str(row.get("title") or row.get("headline") or row.get("text_norm") or "")[:180],
                "source": str(row.get("source", row.get("source_type", "macro"))),
                "date": (
                    pd.to_datetime(row[sort_col]).date().isoformat()
                    if sort_col and pd.notna(row.get(sort_col))
                    else None
                ),
                "events": events,
            }
        )

    score = sector_adjusted_macro_score(sector, all_events)

    if score >= 0.2:
        bias = "BULLISH"
    elif score <= -0.2:
        bias = "BEARISH"
    else:
        bias = "MIXED"

    latest_macro_date = None
    if sort_col and not df.empty and pd.notna(df.iloc[0][sort_col]):
        latest_macro_date = pd.to_datetime(df.iloc[0][sort_col]).date().isoformat()

    return {
        "bias": bias,
        "score": score,
        "confidence": min(0.9, abs(score) + 0.35),
        "events": all_events,
        "latest_macro_date": latest_macro_date,
        "headlines_used": headlines[:5],
    }


def append_global_macro_item(
    title: str,
    source: str,
    published_at: str | None = None,
    text: str | None = None,
) -> Dict[str, Any]:
    df = _read_store()
    row = {
        "title": title,
        "headline": title,
        "text": text or title,
        "text_norm": text or title,
        "source": source,
        "source_type": "macro",
        "published_at": published_at,
    }

    incoming = pd.DataFrame([row])
    if "published_at" in incoming.columns:
        incoming["published_at"] = pd.to_datetime(incoming["published_at"], errors="coerce")

    if df.empty:
        combined = incoming
    else:
        combined = pd.concat([df, incoming], ignore_index=True)

    combined["dedupe_key"] = (
        combined["title"].fillna("").astype(str).str.lower().str.strip() + "|"
        + combined["source"].fillna("").astype(str).str.lower().str.strip()
    )
    combined = combined.drop_duplicates(subset=["dedupe_key"]).drop(columns=["dedupe_key"])

    GLOBAL_MACRO_FILE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(GLOBAL_MACRO_FILE_PARQUET, index=False)

    return {"ok": True, "rows": int(len(combined))}