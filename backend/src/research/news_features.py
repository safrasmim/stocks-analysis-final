"""
news_features.py
Item-level text features for real news.

The default scorer is a transparent finance lexicon in the spirit of
Loughran and McDonald (2011), so results are reproducible without a GPU.
FinBERT can be switched on with use_finbert=True; it is loaded lazily and the
study records which scorer produced the numbers.
"""
from __future__ import annotations

import re
from typing import List

import numpy as np
import pandas as pd

POSITIVE = {
    "beat", "beats", "beating", "surge", "surges", "jump", "jumps", "rise", "rises", "rising",
    "record", "growth", "grow", "grows", "profit", "profits", "upgrade", "upgraded", "gain",
    "gains", "strong", "stronger", "rally", "rallies", "expand", "expands", "expansion",
    "dividend", "buyback", "outperform", "improve", "improves", "improved", "boost", "boosts",
    "higher", "win", "wins", "award", "awarded", "approve", "approved", "exceed", "exceeds",
}
NEGATIVE = {
    "miss", "misses", "missed", "fall", "falls", "fell", "drop", "drops", "dropped", "decline",
    "declines", "loss", "losses", "downgrade", "downgraded", "weak", "weaker", "cut", "cuts",
    "probe", "lawsuit", "fine", "fined", "penalty", "default", "impairment", "warning", "warns",
    "plunge", "plunges", "slump", "slumps", "lower", "risk", "risks", "concern", "concerns",
    "halt", "halts", "suspend", "suspended", "resign", "resigns", "conflict", "sanctions",
}
UNCERTAIN = {"may", "might", "could", "uncertain", "uncertainty", "possible", "volatile", "volatility"}

EVENT_PATTERNS = {
    "evt_earnings": r"\b(profit|earnings|net income|results|eps|revenue)\b",
    "evt_dividend": r"\b(dividend|buyback|bonus share)\b",
    "evt_rating": r"\b(upgrade|downgrade|rating|outlook)\b",
    "evt_oil": r"\b(oil|brent|crude|opec)\b",
    "evt_rates": r"\b(interest rate|repo|sama|federal reserve|fed)\b",
    "evt_geopolitics": r"\b(war|conflict|attack|sanction|missile|tension)\b",
}

NEWS_FEATURES = ["lex_pos", "lex_neg", "lex_unc", "lex_tone", *EVENT_PATTERNS.keys()]
FINBERT_FEATURES = ["fb_pos", "fb_neg", "fb_tone"]


def _tok(t: str) -> List[str]:
    return re.findall(r"[a-z']+", t.lower())


def lexicon_features(texts: pd.Series) -> pd.DataFrame:
    rows = []
    for t in texts.fillna("").astype(str):
        w = _tok(t); n = max(len(w), 1)
        pos = sum(x in POSITIVE for x in w); neg = sum(x in NEGATIVE for x in w)
        unc = sum(x in UNCERTAIN for x in w)
        row = {"lex_pos": pos / n, "lex_neg": neg / n, "lex_unc": unc / n,
               "lex_tone": (pos - neg) / max(pos + neg, 1)}
        low = t.lower()
        for k, pat in EVENT_PATTERNS.items():
            row[k] = float(bool(re.search(pat, low)))
        rows.append(row)
    return pd.DataFrame(rows, index=texts.index)


def finbert_features(texts: pd.Series, model_name: str = "ProsusAI/finbert",
                     batch_size: int = 16) -> pd.DataFrame:
    from transformers import pipeline  # lazy import, optional dependency
    clf = pipeline("text-classification", model=model_name, top_k=None, truncation=True)
    out = []
    for i in range(0, len(texts), batch_size):
        for res in clf(texts.iloc[i:i + batch_size].fillna("").tolist()):
            d = {r["label"].lower(): r["score"] for r in res}
            out.append({"fb_pos": d.get("positive", 0.0), "fb_neg": d.get("negative", 0.0),
                        "fb_tone": d.get("positive", 0.0) - d.get("negative", 0.0)})
    return pd.DataFrame(out, index=texts.index)
