"""
universe.py
The stock universe used by the data scripts, the study and the hybrid engine.

The core eight stocks of config.TICKERS are always included. A wider universe,
chosen by liquidity from the downloaded prices (scripts/select_universe.py),
is saved to data/registry/universe.json and added on top. Choosing stocks by
traded value from data, rather than by hand, keeps the selection rule
reproducible and stated in advance.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict

try:
    from .config import DATA_DIR, TICKERS
except Exception:  # config needs pydantic-settings
    DATA_DIR = Path(__file__).resolve().parents[1] / "data"
    TICKERS = {}

UNIVERSE_FILE = DATA_DIR / "registry" / "universe.json"
NEWS_FILE = DATA_DIR / "ingested" / "tdwl_news_announcements.parquet"
_NAME = re.compile(r"^\s*(?:The\s+)?(.{3,90}?)(?:\s+|(?<=\.))(?:announces?|announcement|invites|clarifies|signs|obtains)\b", re.I)
_names_cache: Dict = {"mtime": None, "names": {}}


def names_from_announcements(path: Path = NEWS_FILE) -> Dict[str, str]:
    """Company names read from the exchange's own announcement titles
    ("Saudi Industrial Development Company (SIDC) Announces ..."), for stocks
    whose name is not configured. The most common form per ticker is used."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _names_cache["mtime"] == mtime:
        return _names_cache["names"]
    names: Dict[str, str] = {}
    try:
        import pandas as pd
        df = pd.read_parquet(path, columns=["ticker", "headline", "item_type"])
        df = df[df["item_type"].astype(str) == "announcement"]
        for tk, heads in df.groupby(df["ticker"].astype(str))["headline"]:
            found = [m.group(1).strip(" -–,.") for m in map(_NAME.match, heads.astype(str)) if m]
            if found:
                names[tk] = Counter(found).most_common(1)[0][0]
    except Exception:
        names = {}
    _names_cache.update(mtime=mtime, names=names)
    return names


def load_universe() -> Dict[str, Dict[str, str]]:
    out = {code: dict(info) for code, info in TICKERS.items()}
    if UNIVERSE_FILE.exists():
        try:
            extra = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8")).get("tickers", {})
        except Exception:
            extra = {}
        for code, info in extra.items():
            out.setdefault(str(code), {"name": info.get("name", str(code)),
                                       "sector": info.get("sector", "General"),
                                       "description": info.get("description", "")})
    missing = [c for c, i in out.items() if not i.get("name") or i["name"] == c]
    if missing:
        found = names_from_announcements()
        for c in missing:
            if c in found:
                out[c]["name"] = found[c]
    return out
