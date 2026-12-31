# Operations runbook: Tadawul signal service

## Daily schedule (Asia/Riyadh)
| Time | What | Where |
| --- | --- | --- |
| 15:00 | Tadawul continuous session closes | |
| 16:00 Sun-Thu | `scripts/daily_pipeline.py` (scheduler container) | `backend/data/production/` |
| Weekly | Re-run the validation study on the latest data | `POST /production/validate` or `scripts/run_validation_study.py` |

## Reading the daily status
`GET /production/health` or the Production tab.

| Status | Meaning | Action |
| --- | --- | --- |
| ok | Data fresh, model current, no drift | None |
| warn | Published with caveats (gate not passed, drift, short history, limit moves) | Read the run log; warnings from the gate are expected until an edge is proven |
| block | Nothing published (stale or invalid prices) | Check the price feed: `python scripts/fetch_mubasher_ohlc.py`, then `python scripts/daily_pipeline.py` |
| stale_run | No run for 36 hours | Check the scheduler container: `docker compose logs scheduler` |

## Common procedures
**Retrain** after drift (any feature PSI above 0.25), a data correction or a new ticker:
```bash
docker compose exec api python scripts/daily_pipeline.py --retrain
docker compose exec api python scripts/run_validation_study.py      # refresh the evidence the gate reads
```
**Roll back a model**: write the previous version name into `data/production/models/LATEST`
(list versions with `ls data/production/models`). Every version keeps its `MODEL_CARD.md` and `meta.json`.

**Back up** the ledger, registry, reports and audit log:
```bash
python backend/scripts/backup_state.py            # writes backend/backups/state-YYYYmmddTHHMMSS.tar.gz
```
The ledger is the live track record and cannot be rebuilt from prices, so back it up daily.

**Price limit warning**: a move beyond +/-10% usually means a split, rights issue or bad tick.
Check the corporate action; if it is a bad tick, correct the source file and re-run.

## Replay
`python backend/scripts/replay_ledger.py --start 2025-03-01` rebuilds what the ledger would have recorded,
training each model only on labels known before the scored day and refitting every 21 trading days. It is
written to `replay_ledger.sqlite`, shown under Replay in the Production tab, and never mixed with the live ledger.

## Alerts
Set `ALERT_WEBHOOK_URL` (https only) to post a short status message to Slack, Teams or a monitoring
service whenever a run ends in `warn` or `block`. Alerts carry the status and failing steps only.

## Security
- Set `PROD_API_KEY`; job endpoints then need the `X-API-Key` header. Rotate it by editing `.env` and restarting.
- Restrict `CORS_ORIGINS` to the dashboard's address.
- The containers run as a non-root user; only `backend/data` is writable state.
- Every job is recorded in `data/production/audit.jsonl` with who triggered it, its arguments and outcome.

## What the service will not do
It does not place orders. It marks every signal "monitor only" until the walk-forward study shows a
Holm-significant edge with positive net Sharpe at 10 bps, and it never rewrites a published signal.
