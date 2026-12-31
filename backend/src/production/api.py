"""
api.py
FastAPI router for the production service.

Read endpoints are open so the dashboard can show them.  Endpoints that run
jobs (retraining, the validation study) require the X-API-Key header when the
PROD_API_KEY environment variable is set; in development, with no key set,
they are open and /production/health says so.
"""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import PlainTextResponse
from starlette.concurrency import run_in_threadpool

from . import audit
from .ledger import Ledger
from .registry import Registry
from .service import run_daily

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
PROD_DIR = DATA_DIR / "production"
router = APIRouter(prefix="/production", tags=["Production"])


def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    key = os.environ.get("PROD_API_KEY")
    if key and not (x_api_key and secrets.compare_digest(x_api_key, key)):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key")


def _report():
    f = PROD_DIR / "daily_report.json"
    if not f.exists():
        raise HTTPException(status_code=404, detail="No daily run yet. Run scripts/daily_pipeline.py.")
    from ..research.study import _clean
    return _clean(json.loads(f.read_text()))


@router.get("/health")
def health():
    f = PROD_DIR / "daily_report.json"
    out = {"api": "ok", "auth": "api key required for jobs" if os.environ.get("PROD_API_KEY")
           else "open (set PROD_API_KEY in production)"}
    if not f.exists():
        return {**out, "status": "not_initialised", "detail": "No daily run yet."}
    r = json.loads(f.read_text())
    age_h = (pd.Timestamp.utcnow() - pd.Timestamp(r["run_at"])).total_seconds() / 3600
    return {**out, "status": r["status"], "last_run_at": r["run_at"], "hours_since_run": round(age_h, 1),
            "stale_run": age_h > 36, "data_quality": r["quality"]["status"],
            "model_version": r.get("model", {}).get("version"), "tradable": r.get("gate", {}).get("tradable"),
            "drift": r.get("drift", {}).get("status")}


@router.get("/report")
def report():
    return _report()


@router.get("/signals")
def signals():
    r = _report()
    if not r.get("published"):
        raise HTTPException(status_code=409, detail="Latest run was blocked by data-quality checks.")
    return r["signals"]


@router.get("/ledger")
def ledger(limit: int = 500, kind: str = "live"):
    """kind=live: the append-only record of published signals.
    kind=replay: the no-look-ahead replay from scripts/replay_ledger.py (a backtest, kept separate)."""
    from ..research.study import _clean
    name = "replay_ledger.sqlite" if kind == "replay" else "ledger.sqlite"
    if kind == "replay" and not (PROD_DIR / name).exists():
        raise HTTPException(status_code=404, detail="No replay yet. Run scripts/replay_ledger.py --start YYYY-MM-DD.")
    led = Ledger(PROD_DIR / name)
    df = led.frame().tail(limit)
    return _clean({"track_record": led.track_record(), "rows": df.to_dict("records")})


@router.post("/run", dependencies=[Depends(require_api_key)])
async def run(retrain: bool = False, source: str = "auto"):
    r = await run_in_threadpool(run_daily, DATA_DIR, retrain, source, None, 30, False, "api")
    return {"status": r["status"], "steps": r["steps"]}


@router.get("/audit")
def audit_log(n: int = 50):
    return {"events": audit.tail(PROD_DIR / "audit.jsonl", n)}


@router.get("/model-card", response_class=PlainTextResponse)
def model_card_text():
    reg = Registry(PROD_DIR / "models")
    if not reg.versions():
        raise HTTPException(status_code=404, detail="No model registered yet.")
    _, meta = reg.load()
    p = reg.root / meta["version"] / "MODEL_CARD.md"
    return p.read_text() if p.exists() else "No model card yet; run the daily pipeline."


@router.post("/validate", dependencies=[Depends(require_api_key)])
async def validate(source: str = "auto", news_tz: str = "UTC", dead_zone: float = 0.0):
    from ..research.runner import run_validation
    r = await run_in_threadpool(run_validation, DATA_DIR, source, news_tz, dead_zone)
    audit.append(PROD_DIR / "audit.jsonl", {"job": "validation", "triggered_by": "api",
                                            "args": {"source": source, "news_tz": news_tz, "dead_zone": dead_zone}})
    return {"status": "ok", "runtime_sec": r["runtime_sec"], "data_sources": r["data_sources"],
            "questions": [{k: q[k] for k in ("id", "status")} for q in r["examiner_questions"]]}
