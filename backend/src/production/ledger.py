"""
ledger.py
Append-only record of every published signal, later scored against the
realised next-day excess return.  This is the live out-of-sample test: unlike
a backtest, nothing in the ledger can be revised after the fact, so it is the
evidence a user should trust most.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
  as_of TEXT NOT NULL, ticker TEXT NOT NULL, model_version TEXT NOT NULL,
  prob REAL NOT NULL, signal TEXT, action TEXT, tradable INTEGER,
  data_hash TEXT, published_at TEXT NOT NULL,
  realised_excess REAL, scored_at TEXT,
  PRIMARY KEY (as_of, ticker, model_version)
);
"""


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as c:
            c.executescript(SCHEMA)

    def _con(self):
        return sqlite3.connect(self.path)

    def record(self, scored: Dict, model_version: str, data_hash: str) -> int:
        now = pd.Timestamp.utcnow().isoformat()
        rows = [(s["Date"], str(s["ticker"]), model_version, float(s["prob_outperform"]), s["signal"],
                 s["action"], int(bool(scored["gate"].get("tradable"))), data_hash, now)
                for s in scored["signals"]]
        with self._con() as c:
            # INSERT OR IGNORE keeps the first publication: a signal is never rewritten.
            cur = c.executemany("INSERT OR IGNORE INTO signals (as_of, ticker, model_version, prob, signal, "
                                "action, tradable, data_hash, published_at) VALUES (?,?,?,?,?,?,?,?,?)", rows)
            return cur.rowcount

    def score(self, prices: pd.DataFrame, market: Optional[pd.DataFrame] = None) -> int:
        p = prices[["Date", "ticker", "Close"]].copy()
        p["Date"] = pd.to_datetime(p["Date"]).dt.normalize()
        p["ticker"] = p["ticker"].astype(str)
        p = p.sort_values(["ticker", "Date"]).drop_duplicates(["ticker", "Date"])
        p["fwd"] = p.groupby("ticker")["Close"].shift(-1) / p["Close"] - 1
        if market is not None and len(market):
            m = market[["Date", "Close"]].copy(); m["Date"] = pd.to_datetime(m["Date"]).dt.normalize()
            m = m.sort_values("Date").drop_duplicates("Date")
            m["mfwd"] = m["Close"].shift(-1) / m["Close"] - 1
            p = p.merge(m[["Date", "mfwd"]], on="Date", how="left")
        else:
            p["mfwd"] = p.groupby("Date")["fwd"].transform("mean")
        p["exc"] = p["fwd"] - p["mfwd"]
        look = {(d.strftime("%Y-%m-%d"), t): e for d, t, e in p[["Date", "ticker", "exc"]].dropna().itertuples(index=False)}
        now = pd.Timestamp.utcnow().isoformat()
        n = 0
        with self._con() as c:
            pending = c.execute("SELECT as_of, ticker, model_version FROM signals WHERE realised_excess IS NULL").fetchall()
            for a, t, v in pending:
                if (a, t) in look:
                    c.execute("UPDATE signals SET realised_excess=?, scored_at=? WHERE as_of=? AND ticker=? AND model_version=?",
                              (float(look[(a, t)]), now, a, t, v))
                    n += 1
        return n

    def frame(self) -> pd.DataFrame:
        with self._con() as c:
            return pd.read_sql_query("SELECT * FROM signals ORDER BY as_of, ticker", c)

    def track_record(self) -> Dict:
        df = self.frame()
        s = df.dropna(subset=["realised_excess"])
        if s.empty:
            return {"published": int(len(df)), "scored": 0, "days": 0}
        s = s.assign(hit=((s["prob"] > 0.5) == (s["realised_excess"] > 0)).astype(int),
                     pos=np.sign(s["prob"] - 0.5))
        daily = s.groupby("as_of").apply(lambda g: pd.Series({
            "hit_rate": g["hit"].mean(), "ls_return": (g["pos"] * g["realised_excess"]).mean()}))
        ls = daily["ls_return"]
        return {"published": int(len(df)), "scored": int(len(s)), "days": int(len(daily)),
                "hit_rate": float(s["hit"].mean()),
                "mean_daily_ls_bps_gross": float(ls.mean() * 1e4),
                "ann_sharpe_gross": float(ls.mean() / ls.std() * np.sqrt(250)) if len(ls) > 2 and ls.std() > 0 else None,
                "cumulative": [{"date": d, "cum_ls_return": float(v)} for d, v in ls.cumsum().items()]}
