# Merged Upgrade Notes

This package is a merged upgrade scaffold built on your uploaded repo.

## What was upgraded
- Backend API rewritten around hybrid signal logic.
- Explicit fallback behavior when same-day news/announcements do not exist.
- OHLC fallback returns dates so thesis claims remain transparent.
- Sector basket rebalanced for stronger macro coverage.
- Frontend updated to surface fallback dates, latest item dates, and hybrid inference.
- `backend/requirements.txt` expanded.

## What still needs real data work
- Wire real Saudi Exchange + Mubasher ingestion into the ingestion endpoints.
- Replace sample data with 2022+ real OHLC + announcements + news.
- Retrain tree/LSTM models with walk-forward evaluation.
- Add tests and persistent database storage.

## Thesis note
Using OHLC when same-day news is unavailable does **not** break the thesis.
It strengthens it if you describe the system as a **hybrid multimodal signal engine** with:
1. news/announcement-first inference,
2. prior-dated-item fallback, and
3. OHLC-only fallback when textual evidence is absent.
