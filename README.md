# Tadawul stock movement prediction: news, macro and prices

MSc project, M I M Safras (248270E), University of Moratuwa.

The system predicts the next-day direction of Tadawul stocks relative to the
market, using price history, daily macro and market series, and timestamped
financial news.  Its central design goal is that every reported number
survives the questions an examiner would ask: real data, labels from prices,
strictly chronological evaluation, news that was public before the decision,
strong baselines, significance tests, and net-of-cost economic value.

## Quick start

```bash
cd backend
pip install -r requirements.txt
python scripts/run_validation_study.py --fetch   # downloads real data, runs the study
uvicorn src.app:app --reload                     # API on :8000
cd ../frontend && npm install && npm start       # dashboard on :3000
```

Without `--fetch` the study runs on whatever data is already in `backend/data`.
`python scripts/export_thesis_tables.py` then writes the results-chapter tables to
`data/validation/thesis_tables.md`, so the thesis and the app show the same numbers.

### Using the live Mubasher TDWL data

The live pipeline writes Tadawul prices to `data/processed/ohlc_tdwl.csv`
(`scripts/fetch_mubasher_ohlc.py`) and news and announcements to
`data/ingested/tdwl_news_announcements.parquet`
(`scripts/fetch_tdwl_news_announcements.py`).  When those files exist the study
uses them automatically:

```bash
python scripts/run_validation_study.py --source mubasher                     # timestamps as tagged (UTC)
python scripts/run_validation_study.py --source mubasher --news-tz Asia/Riyadh --out data/validation_riyadh
```

The ingester tags Mubasher timestamps as UTC without checking the feed's clock.
Running both ways shows whether any news effect depends on that assumption,
because a three-hour error moves items across the 15:00 close.

The live signal page (`NewsSignalPanel`) and `scripts/train_all_models.py`
are a demonstration.  The training script's default stratified random split
mixes future days into training, so its scores are an upper bound; the thesis
results come only from the walk-forward study.

## Validity Lab

`backend/src/research/` is a leakage-safe evaluation framework:

| Module | Examiner question it answers |
| --- | --- |
| `data_audit.py` | Is the data real, sourced and dated? (template-share and persistence tests) |
| `alignment.py` | Was each news item public before the 15:00 Riyadh decision cutoff? |
| `labels.py` | Is the target the next-day excess return over the market, from prices only? |
| `features_price.py` | Do features use only past data? (truncation test) |
| `walkforward.py` | Is every test fold strictly after its training data, with an embargo? |
| `baselines.py` | Does the model beat majority, persistence, reversal, momentum and a price-only logit? |
| `metrics.py` | Balanced accuracy, MCC, AUC, Brier and log loss, not accuracy alone |
| `stats_tests.py` | Pesaran-Timmermann and a date-clustered directional test, Diebold-Mariano, McNemar, block bootstrap, Deflated Sharpe |
| `robustness.py` | Do conclusions survive other design choices? Could a real effect be detected (power)? Which features matter, and is that stable? |
| `backtest.py` | Net-of-cost Sharpe, cost sweep and break-even cost |
| `leakage.py` | Label-shuffle placebo, future-feature canary, legacy label agreement |
| `event_study.py` | Do announcements move prices on the day they become public, and is anything left for the next day? (market-model abnormal returns) |
| `study.news_positive_control` | Would the pipeline find a real news effect? Synthetic news with known accuracy is fed through the real alignment |
| `adapters.py` | Reads the live pipeline's Mubasher TDWL prices and announcements |
| `study.py` | Runs everything and writes `data/validation/validity_report.json` |

The dashboard's **Validity Lab** tab and the `/research/*` API endpoints read
that report, so the app and the thesis always show the same numbers.

Tests: `python tests/test_research.py`

## Data sources

* Prices and TASI: Yahoo Finance (`scripts/fetch_macro_market.py`)
* Macro and market: Brent, US dollar index, US 10-year yield, VIX, each lagged
  one business day so a Riyadh decision only sees the previous US close
* News: GDELT 2.0 DOC API headlines with first-seen timestamps
  (`scripts/fetch_news_gdelt.py`)

## Note on the earlier prototype

`scripts/generate_sample_data.py` and `scripts/scrape_macro_data.py` produce
synthetic template headlines and random macro values.  The earlier 82%
accuracy was measured on those templates, whose labels were set by each
template's tone, with a random 80/20 split and an LDA model fitted on all rows.
The Validity Lab shows that those labels agree with real next-day price moves
only about as often as a coin flip.  The prototype is kept as the "headline
demo" tab and as a cautionary example in the thesis, not as a result.

## Production service

`backend/src/production/` turns the validated design into a daily, monitored
service.  It never publishes more confidence than the evidence supports.

| Step | Module | What it guarantees |
| --- | --- | --- |
| Data checks | `data_quality.py` | Stale, missing, non-positive or limit-breaking prices block or flag the run (Tadawul +/-10% limit, Sun-Thu week) |
| Model registry | `registry.py` | Each model version stores its data hash, training window, features, code version and settings |
| Evidence gate | `signals.py` | Signals are marked "monitor only" unless the walk-forward study shows a Holm-significant edge with positive net Sharpe at 10 bps |
| Ledger | `ledger.py` | Every published signal is written once (never rewritten) and scored against the realised next-day excess return: a live out-of-sample record |
| Drift | `monitor.py` | Population stability index of every feature against the training sample |

```bash
cd backend
python scripts/daily_pipeline.py --retrain     # first run
python scripts/daily_pipeline.py --fetch       # daily, after the 15:00 close
# exit code 0 ok, 1 published with warnings, 2 blocked
```

API: `GET /production/health`, `/production/report`, `/production/signals`,
`/production/ledger`, `/production/audit`, `/production/model-card`; `POST /production/run` and `/production/validate` need
the `X-API-Key` header when `PROD_API_KEY` is set.

## Deployment

Operations, alerts, rollback and backups are described in [docs/RUNBOOK.md](docs/RUNBOOK.md).
Every model version gets a `MODEL_CARD.md`, and every job is written to an audit log.


```bash
cp .env.example .env            # set PROD_API_KEY and CORS_ORIGINS
docker compose up --build       # api :8000, dashboard :3000, scheduler at 16:00 Riyadh Sun-Thu
```

`backend/data` is mounted as a volume, so prices, reports, the ledger and the
model registry survive restarts.  CI (`.github/workflows/ci.yml`) runs the
research and production tests, an API smoke test and the frontend build on
every push.
