from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .config import DATA_FILES, TICKERS
from .features.macro_events import macro_score_from_text
from .features.sector_impact import sector_macro_adjustment
from .services.ohlc_fallback import compute_ohlc_fallback, load_ohlc
from .services.news_signal import keyword_sentiment, classify_event_type

logger = logging.getLogger(__name__)


class Predictor:
    """Robust hybrid predictor.

    Priority:
    1. Use trained models if you wire them in later.
    2. Always keep a deterministic hybrid fallback using text + macro + sector + OHLC.
    """

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self._loaded = True
        self._ohlc = load_ohlc(DATA_FILES["ohlc"])

    def load(self) -> None:
        # Existing repo can keep model-loading here later.
        self._loaded = True

    def models_loaded(self) -> bool:
        return self._loaded

    def _hybrid_probability(self, text: str, ticker: str, event_date: Optional[str] = None) -> float:
        base = keyword_sentiment(text)
        macro = macro_score_from_text(text)
        sector_adj = sector_macro_adjustment(ticker, text)
        event_type = classify_event_type(text)

        importance_bonus = {
            "earnings": 0.05,
            "dividend": 0.04,
            "contract": 0.04,
            "guidance": 0.03,
            "regulatory": 0.02,
            "general": 0.0,
            "macro": 0.0,
            "commodity": 0.0,
        }.get(event_type, 0.0)

        ohlc = compute_ohlc_fallback(self._ohlc, ticker)
        ohlc_component = 0.0
        if ohlc is not None:
            ohlc_component = (ohlc.probability_up - 0.5) * 0.50

        composite = (base * 0.45) + (macro * 0.20) + (sector_adj * 0.15) + ohlc_component + importance_bonus
        prob_up = max(min(0.5 + composite, 0.98), 0.02)
        return float(prob_up)

    def predict_single(self, text: str, ticker: str = "", model: str = "hybrid", event_date: Optional[str] = None) -> Dict[str, Any]:
        ticker = str(ticker)
        if ticker not in TICKERS:
            logger.warning("Ticker %s not in configured basket; using generic sector logic.", ticker)
        prob_up = self._hybrid_probability(text=text, ticker=ticker, event_date=event_date)
        if prob_up >= 0.58:
            signal = "BULLISH"
            direction = "UP"
            confidence = prob_up
        elif prob_up <= 0.42:
            signal = "BEARISH"
            direction = "DOWN"
            confidence = 1.0 - prob_up
        else:
            signal = "NEUTRAL"
            direction = "HOLD"
            confidence = 1.0 - abs(prob_up - 0.5) * 2.0
        return {
            "prediction": direction,
            "signal": signal,
            "probability_up": round(prob_up, 4),
            "confidence": round(confidence * 100.0, 1),
            "model_used": model or "hybrid",
        }
