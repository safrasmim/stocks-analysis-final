from __future__ import annotations

from typing import Dict, List

MACRO_KEYWORDS: Dict[str, List[str]] = {
    "pandemic": [
        "covid", "covid-19", "pandemic", "lockdown", "omicron",
        "public health emergency", "outbreak", "coronavirus"
    ],
    "war": [
        "war", "invasion", "conflict", "sanctions", "military strike",
        "airstrike", "geopolitical", "geopolitical tension",
        "geopolitical escalation"
    ],
    "rate_cut": [
        "rate cut", "cuts rates", "lower rates", "fed easing",
        "policy easing", "interest rate cut", "rates cut"
    ],
    "rate_hike": [
        "rate hike", "hikes rates", "higher rates", "tightening",
        "hawkish", "interest rate hike", "rates hike"
    ],
    "oil_rally": [
        "oil rises", "oil rose", "oil rally", "brent rises",
        "brent rose", "higher oil", "opec+ cut", "supply disruption",
        "crude rises", "crude rose"
    ],
    "oil_plunge": [
        "oil falls", "oil fell", "oil plunge", "brent drops",
        "brent falls", "demand fears", "crude falls", "crude fell",
        "lower oil"
    ],
    "gold_rally": [
        "gold rises", "gold rose", "gold rally", "safe haven demand",
        "higher gold"
    ],
    "gold_plunge": [
        "gold plunges", "gold falls", "gold fell", "gold drops",
        "gold selloff", "lower gold"
    ],
    "inflation_cooling": [
        "inflation eases", "cpi cools", "inflation drops",
        "cooling inflation", "lower inflation", "inflation slowed"
    ],
    "inflation_hot": [
        "inflation rises", "inflation surge", "hot cpi",
        "higher inflation", "sticky inflation", "inflation accelerated"
    ],
}

EVENT_IMPACT = {
    "pandemic": -0.65,
    "war": -0.70,
    "rate_cut": 0.30,
    "rate_hike": -0.30,
    "oil_rally": 0.35,
    "oil_plunge": -0.35,
    "gold_rally": -0.10,
    "gold_plunge": 0.05,
    "inflation_cooling": 0.20,
    "inflation_hot": -0.25,
}


def _detected_event_names(text: str) -> List[str]:
    t = (text or "").lower()
    found = []
    for event, words in MACRO_KEYWORDS.items():
        if any(w in t for w in words):
            found.append(event)
    return found


def macro_score_from_text(text: str) -> float:
    events = _detected_event_names(text)
    if not events:
        return 0.0
    total = sum(EVENT_IMPACT.get(event, 0.0) for event in events)
    return max(min(float(total), 1.0), -1.0)


def is_macro_news(text: str) -> bool:
    return bool(_detected_event_names(text))


def detect_macro_events(text: str) -> Dict:
    """
    Rich macro payload expected by training/inference code.
    """
    events = _detected_event_names(text)

    rates_score = 0.0
    oil_score = 0.0
    gold_score = 0.0
    risk_score = 0.0

    for ev in events:
        if ev == "rate_cut":
            rates_score += 1.0
        elif ev == "rate_hike":
            rates_score -= 1.0
        elif ev == "oil_rally":
            oil_score += 1.0
        elif ev == "oil_plunge":
            oil_score -= 1.0
        elif ev == "gold_rally":
            gold_score += 1.0
        elif ev == "gold_plunge":
            gold_score -= 1.0
        elif ev in {"war", "pandemic"}:
            risk_score -= 1.0
        elif ev == "inflation_cooling":
            rates_score += 0.5
        elif ev == "inflation_hot":
            rates_score -= 0.5

    macro_score = macro_score_from_text(text)

    # Backward + forward compatible payload
    return {
        "events": events,
        "detected": {event: True for event in events},
        "is_macro_news": bool(events),
        "macro_event_count": len(events),
        "macro_score": macro_score,
        "rates_score": float(rates_score),
        "oil_score": float(oil_score),
        "gold_score": float(gold_score),
        "risk_score": float(risk_score),
    }


def detect_macro_event_names(text: str) -> List[str]:
    return _detected_event_names(text)


def macro_features(text: str) -> Dict[str, float]:
    payload = detect_macro_events(text)
    return {
        "is_macro_news": float(bool(payload["is_macro_news"])),
        "macro_event_count": float(payload["macro_event_count"]),
        "macro_score": float(payload["macro_score"]),
        "rates_score": float(payload["rates_score"]),
        "oil_score": float(payload["oil_score"]),
        "gold_score": float(payload["gold_score"]),
        "risk_score": float(payload["risk_score"]),
    }