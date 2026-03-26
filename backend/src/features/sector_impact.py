from __future__ import annotations

from .macro_events import detect_macro_events
from ..config import SECTOR_MACRO_SENSITIVITY, TICKERS


def sector_for_ticker(ticker: str) -> str:
    return TICKERS.get(str(ticker), {}).get("sector", "General")


def get_sector_score(ticker: str, text: str) -> dict:
    """
    Sector-aware scoring payload expected by training/inference code.

    Returns keys including:
      - sector
      - score
      - sector_sentiment_score
      - positive_hits
      - negative_hits
    """
    sector = sector_for_ticker(ticker)
    text_l = (text or "").lower()

    sector_keywords = {
        "Banking": {
            "positive": [
                "rate cut", "credit growth", "loan growth", "deposit growth",
                "liquidity support", "strong balance sheet", "margin expansion",
                "profit rise", "earnings growth", "net profit increased",
                "financing growth", "lower funding cost"
            ],
            "negative": [
                "default", "defaults", "higher provisions", "credit stress",
                "margin pressure", "funding cost", "non-performing", "bad loans",
                "profit decline", "earnings decline"
            ],
        },
        "Insurance": {
            "positive": [
                "premium growth", "claims improvement", "underwriting profit",
                "profit rise", "earnings growth", "solvency improvement",
                "net profit increased"
            ],
            "negative": [
                "higher claims", "underwriting loss", "reserve pressure",
                "claims surge", "loss ratio", "profit decline"
            ],
        },
        "Energy": {
            "positive": [
                "oil rises", "crude rises", "higher oil", "strong demand",
                "production increase", "refining margin", "export growth",
                "net profit increased", "dividend"
            ],
            "negative": [
                "oil falls", "crude falls", "oversupply", "price pressure",
                "production cut", "weak demand", "profit decline"
            ],
        },
        "Materials": {
            "positive": [
                "petrochemical recovery", "industrial demand", "export growth",
                "margin recovery", "capacity expansion", "contract award",
                "net profit increased", "profit rise"
            ],
            "negative": [
                "input cost", "weak demand", "margin squeeze",
                "plant outage", "shutdown", "profit decline"
            ],
        },
        "Telecom": {
            "positive": [
                "subscriber growth", "data growth", "enterprise contract",
                "digital expansion", "revenue growth", "5g expansion",
                "net profit increased", "profit rise"
            ],
            "negative": [
                "pricing pressure", "customer churn", "capex burden",
                "competition pressure", "profit decline"
            ],
        },
        "Consumer": {
            "positive": [
                "consumer spending", "retail growth", "demand recovery",
                "store expansion", "sales growth", "profit rise"
            ],
            "negative": [
                "weak spending", "inflation pressure", "margin compression",
                "demand slowdown", "profit decline"
            ],
        },
        "Software": {
            "positive": [
                "digital transformation", "government contract", "saas growth",
                "new platform", "product launch", "recurring revenue",
                "profit rise"
            ],
            "negative": [
                "project delay", "budget cuts", "contract loss",
                "implementation delay", "profit decline"
            ],
        },
        "General": {
            "positive": [
                "profit rise", "earnings growth", "contract award",
                "dividend", "expansion", "approval", "net profit increased"
            ],
            "negative": [
                "profit fall", "loss", "fine", "investigation",
                "downgrade", "delay", "profit decline"
            ],
        },
    }

    kw = sector_keywords.get(sector, sector_keywords["General"])
    positive_hits = [x for x in kw["positive"] if x in text_l]
    negative_hits = [x for x in kw["negative"] if x in text_l]

    raw_score = float(len(positive_hits) - len(negative_hits))
    score = max(-2.0, min(2.0, raw_score))

    return {
        "sector": sector,
        "score": score,
        "sector_sentiment_score": score,
        "positive_hits": positive_hits,
        "negative_hits": negative_hits,
    }


def get_sector_score_value(ticker: str, text: str) -> float:
    return float(get_sector_score(ticker, text)["sector_sentiment_score"])


def sector_macro_adjustment(ticker: str, text: str) -> float:
    """
    Macro-event adjustment weighted by sector sensitivity.
    """
    sector = sector_for_ticker(ticker)
    sensitivity = SECTOR_MACRO_SENSITIVITY.get(
        sector,
        {"rates": 0.5, "oil": 0.5, "risk": 0.5, "gold": 0.1},
    )

    events = detect_macro_events(text)
    score = 0.0

    for event in events:
        if event in {"rate_cut", "rate_hike"}:
            base = 0.18 if event == "rate_cut" else -0.18
            score += base * sensitivity["rates"]

        elif event in {"oil_rally", "oil_plunge"}:
            base = 0.22 if event == "oil_rally" else -0.22
            score += base * sensitivity["oil"]

        elif event in {"war", "pandemic"}:
            score += -0.20 * sensitivity["risk"]

        elif event in {"gold_rally", "gold_plunge"}:
            base = -0.06 if event == "gold_rally" else 0.03
            score += base * sensitivity["gold"]

        elif event == "inflation_cooling":
            score += 0.10 * sensitivity["rates"]

        elif event == "inflation_hot":
            score += -0.10 * sensitivity["rates"]

    return max(min(score, 0.5), -0.5)