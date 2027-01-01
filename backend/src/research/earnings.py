"""
earnings.py
Reads the direction of a results announcement from its text.

Sentiment scorers see "XYZ announces its interim financial results" as neutral,
so good and bad results cancel out in an average. What moves a price is the
profit figure, usually in the body: "net profit increased by 23%" or "net profit
of SAR 410 million compared to SAR 352 million". This module pulls that change
out, in English and Arabic, and returns its sign.

Output per item:
    is_results         the item announces financial results
    profit_change_pct  change in net profit against the comparison period, in %
                       (None when the text gives no figure)
    profit_sign        +1 rise, -1 fall or swing to a loss, 0 unknown
"""
from __future__ import annotations

import re
from typing import Dict, Optional

import numpy as np
import pandas as pd

RESULTS = re.compile(
    r"financial results|interim financial|annual financial|results for the (?:period|year|quarter)"
    r"|net (?:profit|income|loss)|earnings per share|النتائج المالية|صافي (?:الربح|الخسارة|الدخل)", re.I)

UP = r"(?:increase[sd]?|rose|rise[sn]?|grew|grow[sn]?|up|jump(?:ed|s)?|surge[sd]?|climb(?:ed|s)?|higher|improve[sd]?)"
DOWN = r"(?:decrease[sd]?|declin(?:ed|es?)|fell|fall[sn]?|drop(?:ped|s)?|down|lower|plunge[sd]?|slump(?:ed|s)?|shr[aui]nk[s]?)"
PROFIT = r"net\s+(?:profit|income|earnings)(?:\s+after\s+zakat(?:\s+and\s+(?:income\s+)?tax)?)?"
PCT = r"(\d+(?:\.\d+)?)\s*(?:%|per\s*cent|percent)"
MONEY = r"(?:SAR|SR|riyals?)?\s*(\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand|mn|bn|m|k)?"

_scale = {"million": 1e6, "mn": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "thousand": 1e3, "k": 1e3}

# "net profit increased by 23%", "net profit rose 23.4 percent"
P_VERB = re.compile(PROFIT + r"[^.%]{0,80}?\b(" + UP + "|" + DOWN + r")\b[^.%]{0,40}?" + PCT, re.I)
# "a 23% increase in net profit"
P_NOUN = re.compile(PCT + r"\s*(increase|rise|growth|jump|decrease|decline|drop|fall)\s+in\s+" + PROFIT, re.I)
# "net profit of SAR 410 million compared to SAR 352 million"
P_LEVELS = re.compile(r"net\s+(profit|loss|income)[^.]{0,40}?" + MONEY + r"[^.]{0,80}?compared\s+(?:to|with)"
                      r"\s+(?:a\s+)?(?:net\s+)?(profit|loss|income)?(?:\s+of)?\s*" + MONEY, re.I)
# Arabic: "ارتفاع صافي الربح بنسبة 23%" / "انخفاض ... بنسبة"
AR_UP = r"(?:ارتفاع|ارتفع|زيادة|نمو|ارتفعت)"
AR_DOWN = r"(?:انخفاض|انخفض|تراجع|هبوط|انخفضت|تراجعت)"
P_AR = re.compile(r"(" + AR_UP + "|" + AR_DOWN + r")[^.%]{0,60}?صافي\s+(?:الربح|الأرباح|الدخل)[^.%]{0,60}?"
                  r"(?:بنسبة\s*)?(\d+(?:[.,]\d+)?)\s*[%٪]")


def _num(v: str, unit: Optional[str]) -> float:
    return float(v.replace(",", "")) * _scale.get((unit or "").lower(), 1.0)


def extract(text: str) -> Dict:
    t = " ".join(str(text or "").split())
    out = {"is_results": bool(RESULTS.search(t)), "profit_change_pct": None, "profit_sign": 0}
    if not t:
        return out
    m = P_VERB.search(t)
    if m:
        sign = 1 if re.fullmatch(UP, m.group(1), re.I) else -1
        out.update(profit_change_pct=sign * float(m.group(2)), profit_sign=sign, is_results=True)
        return out
    m = P_NOUN.search(t)
    if m:
        sign = 1 if m.group(2).lower() in ("increase", "rise", "growth", "jump") else -1
        out.update(profit_change_pct=sign * float(m.group(1)), profit_sign=sign, is_results=True)
        return out
    m = P_LEVELS.search(t)
    if m:
        kind_now, a, ua, kind_prev, b, ub = m.groups()
        now = _num(a, ua) * (-1 if kind_now.lower() == "loss" else 1)
        prev = _num(b, ub or ua) * (-1 if (kind_prev or kind_now).lower() == "loss" else 1)
        if prev != 0:
            pct = (now - prev) / abs(prev) * 100
            out.update(profit_change_pct=round(pct, 2), profit_sign=int(np.sign(pct)), is_results=True)
            return out
    m = P_AR.search(t)
    if m:
        sign = 1 if re.fullmatch(AR_UP, m.group(1)) else -1
        out.update(profit_change_pct=sign * float(m.group(2).replace(",", ".")), profit_sign=sign,
                   is_results=True)
        return out
    # A swing to a loss with no figure still has a clear direction.
    if re.search(r"turn(?:ed|s)?\s+(?:to|into)\s+(?:a\s+)?(?:net\s+)?loss|net\s+loss\s+compared\s+(?:to|with)\s+"
                 r"(?:a\s+)?(?:net\s+)?profit", t, re.I):
        out.update(profit_sign=-1, is_results=True)
    elif re.search(r"net\s+profit\s+compared\s+(?:to|with)\s+(?:a\s+)?(?:net\s+)?loss", t, re.I):
        out.update(profit_sign=1, is_results=True)
    return out


def add_profit_fields(news: pd.DataFrame) -> pd.DataFrame:
    """Adds is_results, profit_change_pct and profit_sign, reading the title and body."""
    n = news.copy()
    body = n["body"].fillna("").astype(str) if "body" in n.columns else ""
    rows = [extract(x) for x in (n["text"].fillna("").astype(str) + " . " + body)]
    f = pd.DataFrame(rows, index=n.index)
    for c in f.columns:
        n[c] = f[c]
    return n
