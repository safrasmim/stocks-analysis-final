"""
score_news_finbert.py  --  score the Mubasher news with a finance language model

    pip install -r requirements-finbert.txt
    python scripts/score_news_finbert.py

Scores every news item and announcement with FinBERT (ProsusAI/finbert, a
BERT model trained on financial text) and saves the probabilities to
data/ingested/news_finbert.csv. The validation study then adds "finbert" and
"price+finbert" feature sets next to the word-list features, on the same folds
and inside the same multiple-testing correction, so an examiner can see
whether a stronger text model changes the news result.

Items already scored are skipped, so rerunning after a news update only scores
the new items. The model runs on a CPU; about 1,000 headlines take a few minutes.
"""
import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research.adapters import find_mubasher, mubasher_news_to_events  # noqa: E402
from src.research.news_features import finbert_features  # noqa: E402

OUT = Path("data/ingested/news_finbert.csv")


def item_key(df: pd.DataFrame) -> pd.Series:
    raw = df["ticker"].astype(str) + "|" + df["text"].astype(str).str.strip()
    return raw.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ProsusAI/finbert")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()

    mub = find_mubasher(Path("data"))
    if mub["news"] is None:
        raise SystemExit("No Mubasher news file. Run scripts/fetch_tdwl_news_announcements.py first.")
    ev = mubasher_news_to_events(mub["news"], "UTC")
    ev["key"] = item_key(ev)
    ev = ev.drop_duplicates("key")

    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["key"])
    if len(done) and "fb_model" in done.columns and (done["fb_model"] != a.model).any():
        print("Existing scores came from another model; rescoring everything.")
        done = pd.DataFrame(columns=["key"])
    todo = ev[~ev["key"].isin(set(done["key"]))]
    print(f"{len(ev)} items, {len(ev) - len(todo)} already scored, scoring {len(todo)} with {a.model} ...")
    if len(todo):
        sc = finbert_features(todo["text"], model_name=a.model, batch_size=a.batch_size)
        new = pd.concat([todo[["key", "ticker", "text"]].reset_index(drop=True), sc.reset_index(drop=True)], axis=1)
        new["fb_model"] = a.model
        new["scored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        done = pd.concat([done, new], ignore_index=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        done.to_csv(OUT, index=False)
    print(f"Saved {len(done)} scores to {OUT}")
    if len(done):
        print("Tone (positive minus negative) by item:")
        print(done["fb_tone"].describe().round(3).to_string())


if __name__ == "__main__":
    main()
