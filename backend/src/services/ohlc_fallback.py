from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import pandas as pd


@dataclass
class OhlcSignal:
    ticker: str
    as_of: str
    probability_up: float
    signal: str
    score: float
    trend_1d: float
    trend_5d: float
    vol_z: float
    explanation: str


def load_ohlc(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["ticker"] = frame["ticker"].astype(str)
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date", "ticker", "Close"])
    frame = frame.sort_values(["ticker", "Date"])
    return frame


def compute_ohlc_fallback(frame: pd.DataFrame, ticker: str) -> Optional[OhlcSignal]:
    if frame.empty:
        return None
    sub = frame[frame["ticker"].astype(str) == str(ticker)].copy()
    if len(sub) < 6:
        return None
    sub = sub.sort_values("Date")
    sub["ret_1d"] = sub["Close"].pct_change()
    sub["ret_5d"] = sub["Close"].pct_change(5)
    sub["vol_ma20"] = sub["Volume"].rolling(20, min_periods=5).mean()
    latest = sub.iloc[-1]
    trend_1d = float(latest.get("ret_1d", 0.0) or 0.0)
    trend_5d = float(latest.get("ret_5d", 0.0) or 0.0)
    vol_ma20 = float(latest.get("vol_ma20", latest.get("Volume", 0.0)) or 1.0)
    vol_z = float((latest.get("Volume", 0.0) / vol_ma20) - 1.0) if vol_ma20 else 0.0

    score = (trend_1d * 3.5) + (trend_5d * 2.0) + (max(min(vol_z, 2.0), -2.0) * 0.05)
    score = max(min(score, 1.0), -1.0)
    probability_up = max(min(0.5 + (score * 0.35), 0.95), 0.05)

    if probability_up >= 0.58:
        signal = "BULLISH"
    elif probability_up <= 0.42:
        signal = "BEARISH"
    else:
        signal = "NEUTRAL"

    return OhlcSignal(
        ticker=str(ticker),
        as_of=str(latest["Date"].date()),
        probability_up=float(round(probability_up, 4)),
        signal=signal,
        score=float(round(score, 4)),
        trend_1d=float(round(trend_1d, 4)),
        trend_5d=float(round(trend_5d, 4)),
        vol_z=float(round(vol_z, 4)),
        explanation=(
            f"Fallback OHLC signal from latest available trading session {latest['Date'].date()}. "
            f"1d return {trend_1d:+.2%}, 5d return {trend_5d:+.2%}, volume shock {vol_z:+.2f}."
        ),
    )
