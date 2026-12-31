"""
registry.py
Versioned model artifacts.  Every artifact records what it was trained on
(data hash, date range, tickers), how (features, model, hyper-parameters,
code version) and the out-of-sample evidence that justified it, so any
published signal can be traced back and reproduced.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


def data_hash(df: pd.DataFrame, cols=("Date", "ticker", "Close")) -> str:
    d = df[list(cols)].copy()
    d["Date"] = pd.to_datetime(d["Date"]).dt.strftime("%Y-%m-%d")
    d = d.sort_values(["ticker", "Date"]).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=False).values.tobytes()).hexdigest()[:16]


def code_version(repo_dir: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class Registry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, model, meta: Dict) -> str:
        version = time.strftime("%Y%m%dT%H%M%S") + "-" + meta.get("data_hash", "nohash")[:8]
        d = self.root / version
        d.mkdir(parents=True, exist_ok=False)
        with open(d / "model.pkl", "wb") as f:
            pickle.dump(model, f)
        meta = {**meta, "version": version, "saved_at": pd.Timestamp.utcnow().isoformat()}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        (self.root / "LATEST").write_text(version)
        return version

    def versions(self):
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and (p / "meta.json").exists())

    def load(self, version: Optional[str] = None):
        version = version or (self.root / "LATEST").read_text().strip() if (self.root / "LATEST").exists() else version
        if not version:
            raise FileNotFoundError("No model in the registry yet. Run scripts/daily_pipeline.py --retrain.")
        d = self.root / version
        with open(d / "model.pkl", "rb") as f:
            model = pickle.load(f)
        return model, json.loads((d / "meta.json").read_text())
