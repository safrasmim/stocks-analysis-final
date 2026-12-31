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
from pathlib import Path
from typing import Dict

try:
    from .config import DATA_DIR, TICKERS
except Exception:  # config needs pydantic-settings
    DATA_DIR = Path(__file__).resolve().parents[1] / "data"
    TICKERS = {}

UNIVERSE_FILE = DATA_DIR / "registry" / "universe.json"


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
    return out
