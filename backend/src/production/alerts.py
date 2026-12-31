"""
alerts.py
Notify an operator when the daily run is blocked or degraded.

Set ALERT_WEBHOOK_URL to any endpoint that accepts a JSON POST (a Slack or
Teams incoming webhook, or an internal monitoring service).  With no URL the
alert is only logged.  Alerts never include prices or signals, only the
status and the failing step, so a misconfigured webhook leaks nothing useful.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Dict

log = logging.getLogger("production.alerts")


def build_message(report: Dict) -> Dict:
    bad = [s for s in report.get("steps", []) if s["status"] != "ok"]
    lines = [f"Tadawul signal service: {report.get('status', 'unknown').upper()} at {report.get('run_at', '')[:16]} UTC"]
    lines += [f"- {s['step']}: {s['status']} ({s['detail'][:200]})" for s in bad]
    return {"text": "\n".join(lines)}


def notify(report: Dict, min_status: str = "warn") -> bool:
    order = {"ok": 0, "warn": 1, "block": 2}
    if order.get(report.get("status"), 2) < order[min_status]:
        return False
    msg = build_message(report)
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if not url:
        log.warning("ALERT (no webhook configured): %s", msg["text"])
        return False
    if not url.startswith("https://"):
        log.error("ALERT_WEBHOOK_URL must use https; alert not sent")
        return False
    req = urllib.request.Request(url, data=json.dumps(msg).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return 200 <= r.status < 300
    except Exception as e:  # an alert failure must never break the run
        log.error("alert failed: %s", e)
        return False
