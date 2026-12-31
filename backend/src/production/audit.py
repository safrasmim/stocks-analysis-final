"""
audit.py
Append-only JSON-lines audit log of every job (daily runs, retraining,
validation studies): when it ran, who triggered it, with what arguments and
what came out.  Kept beside the ledger so the two can be reconciled.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def append(path: Path, event: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"at": pd.Timestamp.utcnow().isoformat(), **event}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def tail(path: Path, n: int = 50) -> List[Dict]:
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-n:]
    return [json.loads(x) for x in lines if x.strip()]
