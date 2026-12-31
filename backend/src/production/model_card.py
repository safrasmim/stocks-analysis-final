"""
model_card.py
Write a model card (Mitchell et al., 2019) beside every registered model:
intended use, data, evaluation, the evidence gate and known limitations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional


def render(meta: Dict, gate: Optional[Dict] = None) -> str:
    g = gate or {}
    fmt = lambda v, d=3: "n/a" if v is None else f"{v:.{d}f}"
    return f"""# Model card: {meta.get('version', 'unversioned')}

## Intended use
Ranks Tadawul stocks by the probability that their next-day close-to-close return beats the market.
Decision support for research and monitoring. Not investment advice. Signals are marked
"monitor only" unless the evidence gate below is passed.

## Model
- Algorithm: {meta.get('model')}
- Target: {meta.get('target')}
- Features (all from closes up to day t): {', '.join(meta.get('features', []))}

## Training data
- Source: {meta.get('data_source')}
- Window: {meta.get('train_start')} to {meta.get('train_end')}, {meta.get('rows')} stock-days
- Tickers: {', '.join(map(str, meta.get('tickers', [])))}
- Share of days that beat the market: {fmt(meta.get('up_share'))}
- Data hash: {meta.get('data_hash')}; code version: {meta.get('code_version')}

## Out-of-sample evidence (walk-forward study)
- AUC: {fmt(g.get('auc'))}
- Holm-adjusted p-value of the directional test: {fmt(g.get('holm_p'))}
- Net Sharpe ratio at 10 bps: {fmt(g.get('net_sharpe_10bps'), 2)}; break-even cost: {fmt(g.get('breakeven_cost_bps'), 1)} bps
- Gate: {"PASSED" if g.get('tradable') else "NOT PASSED"}. {g.get('reason', '')}

## Limitations
- Few stocks and a short history limit statistical power (see the power analysis in the validity report).
- Probabilities are calibrated but close to 0.5; small differences between stocks are not reliable.
- Relationships drift: monitor the PSI report and retrain and re-validate when any feature exceeds 0.25.
- Does not model liquidity, price limits, auction prices or market impact.
- News and macro features are excluded until they pass the same out-of-sample tests.
"""


def write(model_dir: Path, meta: Dict, gate: Optional[Dict] = None) -> Path:
    p = Path(model_dir) / "MODEL_CARD.md"
    p.write_text(render(meta, gate), encoding="utf-8")
    return p
