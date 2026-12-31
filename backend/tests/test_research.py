"""
Tests for the research framework.  Run:  python -m pytest tests  (or python tests/test_research.py)
They check the properties an examiner would probe: alignment timing,
chronological folds, no look-ahead, placebo behaviour, and that the full
study runs with news and macro inputs.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research import alignment, stats_tests
from src.research.features_price import assert_no_lookahead
from src.research.study import run_study
from src.research.walkforward import check_folds, walk_forward_splits


def _prices(n=600, tickers=("A", "B", "C"), seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-01-02", periods=n)
    rows = []
    for t in tickers:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
        rows.append(pd.DataFrame({"Date": days, "Open": c, "High": c * 1.01, "Low": c * 0.99,
                                  "Close": c, "Volume": rng.integers(1e5, 1e6, n), "ticker": t}))
    return pd.concat(rows, ignore_index=True)


def test_alignment_cutoff():
    days = pd.to_datetime(["2024-03-03", "2024-03-04", "2024-03-05"])   # Sun, Mon, Tue
    pub = pd.Series(pd.to_datetime(["2024-03-03 08:00", "2024-03-03 13:30",
                                    "2024-03-02 09:00"]).tz_localize("UTC"))
    # 08:00 UTC = 11:00 Riyadh, before cutoff -> same day; 13:30 UTC = 16:30 -> next day;
    # Saturday -> Sunday.
    d = alignment.assign_decision_day(pub, days)
    assert list(d.dt.strftime("%Y-%m-%d")) == ["2024-03-03", "2024-03-04", "2024-03-03"]


def test_folds_chronological():
    dates = pd.Series(pd.bdate_range("2022-01-01", periods=500).repeat(3))
    folds = walk_forward_splits(dates, n_folds=4, embargo=2)
    assert check_folds(folds, dates)["passed"]


def test_no_lookahead():
    assert assert_no_lookahead(_prices(300))["passed"]


def test_pesaran_timmermann_random():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000); x = rng.integers(0, 2, 2000)
    assert stats_tests.pesaran_timmermann(y, x)["p_value"] > 0.01


def test_full_study_with_news_and_macro():
    p = _prices()
    days = sorted(p["Date"].unique())
    rng = np.random.default_rng(2)
    news = pd.DataFrame({
        "ticker": rng.choice(["A", "B", "C"], 400),
        "published_at": [pd.Timestamp(days[i]) + pd.Timedelta(hours=int(h))
                         for i, h in zip(rng.integers(0, len(days) - 2, 400), rng.integers(0, 23, 400))],
        "text": rng.choice(["Company profit jumps on record growth", "Company shares fall after loss warning",
                            "Oil prices rise as OPEC cuts output"], 400),
        "source": "test", "url": [f"u{i}" for i in range(400)]})
    macro = pd.DataFrame({"date": days, "brent_ret_1": rng.normal(0, 0.02, len(days)), "source": "test"})
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        p.to_csv(d / "p.csv", index=False); news.to_csv(d / "n.csv", index=False)
        macro.to_csv(d / "m.csv", index=False)
        r = run_study(d / "p.csv", d / "out", macro_path=d / "m.csv", news_path=d / "n.csv",
                      n_folds=3, min_rows_per_ticker=100)
    assert r["integrity"]["news_published_before_decision"]["passed"]
    assert r["integrity"]["label_shuffle_placebo"]["passed"]
    assert r["integrity"]["future_canary"]["passed"]
    models = {x["model"] for x in r["results"]}
    assert "logistic:price+macro+news" in models



def test_clustered_directional_test_size():
    # Under the null, with strong same-day dependence, the clustered test should
    # reject far less often than the naive Pesaran-Timmermann test.
    rng = np.random.default_rng(3)
    rej_naive = rej_clu = 0
    for _ in range(100):
        days = np.repeat(np.arange(300), 4)
        common = np.repeat(rng.integers(0, 2, 300), 4)
        y = np.where(rng.random(1200) < 0.8, common, rng.integers(0, 2, 1200))
        x = np.repeat(rng.integers(0, 2, 300), 4)
        rej_naive += stats_tests.pesaran_timmermann(y, x)["p_value"] < 0.05
        rej_clu += stats_tests.clustered_directional_test(y, x, days)["p_value"] < 0.05
    assert rej_clu <= 12 and rej_clu <= rej_naive



def test_mubasher_adapters_and_timezone():
    from src.research.adapters import mubasher_news_to_events, mubasher_ohlc_to_prices
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ohlc = pd.DataFrame({"date": ["2024-03-03", "2024-03-04", "2024-03-04"], "ticker": ["1120"] * 3,
                             "open": [1, 2, 2.5], "high": [1, 2, 2.5], "low": [1, 2, 2.5],
                             "close": [1, 2, 2.5], "volume": [10, 20, 30]})
        ohlc.to_csv(d / "ohlc.csv", index=False)
        p = mubasher_ohlc_to_prices(d / "ohlc.csv")
        assert list(p.columns[:6]) == ["Date", "Open", "High", "Low", "Close", "Volume"]
        assert len(p) == 2 and p["Close"].iloc[-1] == 2.5          # duplicate day keeps the last row
        news = pd.DataFrame({"ticker": ["1120"], "headline": ["Board approves dividend"],
                             "published_at": ["2024-03-03T13:00:00+00:00"],
                             "raw_datetime": ["20240303130000"], "item_type": ["announcement"]})
        news.to_csv(d / "news.csv", index=False)
        days = pd.to_datetime(["2024-03-03", "2024-03-04"])
        as_utc = mubasher_news_to_events(d / "news.csv", "UTC")
        as_ksa = mubasher_news_to_events(d / "news.csv", "Asia/Riyadh")
        # 13:00 read as UTC is 16:00 Riyadh, after the 15:00 close -> next day;
        # 13:00 read as Riyadh time is before the close -> same day.
        d_utc = alignment.assign_decision_day(as_utc["published_at"], days).dt.strftime("%Y-%m-%d").iloc[0]
        d_ksa = alignment.assign_decision_day(as_ksa["published_at"], days).dt.strftime("%Y-%m-%d").iloc[0]
        assert (d_utc, d_ksa) == ("2024-03-04", "2024-03-03")


def test_event_study_recovers_injected_effect():
    from src.research.event_study import run_event_study
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2022-01-02", periods=500)
    rows, news = [], []
    for t in ("A", "B", "C", "D"):
        r = rng.normal(0, 0.01, len(days))
        ev = rng.choice(np.arange(150, 490), 25, replace=False)
        r[ev] += 0.03          # day-0 reaction
        r[ev + 1] += 0.01      # one more day of drift
        c = 100 * np.cumprod(1 + r)
        rows.append(pd.DataFrame({"Date": days, "Close": c, "ticker": t}))
        for i in ev:   # published 11:00 Riyadh on the event day
            news.append({"ticker": t, "published_at": (days[i] + pd.Timedelta(hours=8)).tz_localize("UTC"),
                         "text": "Board approves record dividend"})
    out = run_event_study(pd.concat(rows, ignore_index=True), pd.DataFrame(news))
    row = next(x for x in out["table"] if x["group"] == "all")
    assert out["n_events"] >= 90
    assert abs(row["day0"]["mean"] - 0.03) < 0.006 and row["day0"]["p"] < 1e-6
    assert abs(row["next"]["mean"] - 0.01) < 0.005 and row["next"]["p"] < 0.01
    assert row["pre"]["p"] > 0.01     # nothing before the item was public


def test_prototype_dataset_audit_flags_twins_and_label_feature():
    from src.research.leakage import audit_prototype_dataset
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2025-09-01", periods=60)
    rows = []
    for t in ("1120", "2010"):
        for d in days:
            o, c = 100.0, 100 + rng.normal(0, 1)
            for _ in range(rng.integers(1, 4)):        # one to three items per stock-day
                rows.append({"ticker": t, "date": d, "label": int(c > o),
                             "body_strength": (c - o) / 2.0, "vol_surge": rng.random()})
    a = audit_prototype_dataset(pd.DataFrame(rows))
    assert a["random_split"]["test_rows_with_same_stock_day_in_train"] > 0.3
    assert a["label_written_into_feature"] and len(a["flags"]) == 3

def test_corporate_action_gap_is_back_adjusted():
    import numpy as np
    from src.research.adapters import adjust_corporate_actions
    d = pd.date_range("2025-01-01", periods=30, freq="B")
    c = np.linspace(100, 110, 30)
    c[15:] = c[15:] / 1.25                      # 1-for-4 bonus issue on day 15
    v = np.full(30, 1000.0)
    df = pd.DataFrame({"Date": d, "Open": c, "High": c, "Low": c, "Close": c, "Volume": v, "ticker": "X"})
    df.loc[20, "Open"] = df.loc[19, "Close"] * 1.09   # a normal 9% gap stays
    r = adjust_corporate_actions(df)
    assert len(r.attrs["corporate_actions"]) == 1
    assert r["Close"].pct_change().abs().max() < 0.02
    assert abs(r["Close"].iloc[-1] - c[-1]) < 1e-9     # latest prices unchanged


def test_market_wide_gap_is_flagged_not_adjusted():
    import numpy as np
    from src.research.adapters import adjust_corporate_actions
    d = pd.date_range("2025-01-01", periods=30, freq="B")
    frames = []
    for t, f in (("A", 0.7), ("B", 1.2), ("C", 0.8)):
        c = np.linspace(100, 110, 30); c[15:] = c[15:] * f
        frames.append(pd.DataFrame({"Date": d, "Open": c, "High": c, "Low": c, "Close": c,
                                    "Volume": 1000.0, "ticker": t}))
    r = adjust_corporate_actions(pd.concat(frames))
    assert r.attrs["corporate_actions"] == [] and len(r.attrs["suspect_days"]) == 1


def test_finbert_scores_attach_by_ticker_and_text():
    import hashlib, tempfile
    from pathlib import Path
    from src.research.adapters import attach_finbert
    ev = pd.DataFrame({"ticker": ["1120", "2010"], "text": ["A profit rise", "A loss"],
                       "published_at": pd.to_datetime(["2025-01-05 08:00", "2025-01-06 08:00"], utc=True)})
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "ingested").mkdir()
        key = hashlib.sha1("1120|A profit rise".encode()).hexdigest()
        pd.DataFrame({"key": [key], "fb_pos": [0.9], "fb_neg": [0.05], "fb_tone": [0.85]}).to_csv(
            Path(d) / "ingested" / "news_finbert.csv", index=False)
        out = attach_finbert(ev, d)
    assert out.loc[0, "fb_tone"] == 0.85 and pd.isna(out.loc[1, "fb_tone"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)


def test_profit_change_extractor_english_and_arabic():
    from src.research.earnings import extract
    assert extract("Net profit after Zakat and tax increased by 23.4%")["profit_change_pct"] == 23.4
    assert extract("a 12% decline in net profit")["profit_sign"] == -1
    lv = extract("Net profit of SAR 410 million compared to SAR 352 million")
    assert lv["profit_sign"] == 1 and abs(lv["profit_change_pct"] - 16.48) < 0.01
    assert extract("Net loss of SAR 20 million compared to a net profit of SAR 15 million")["profit_sign"] == -1
    assert extract("تراجع صافي الأرباح بنسبة 7.5٪")["profit_sign"] == -1
    neutral = extract("XYZ announces its interim financial results for the period ending 2026-09-30")
    assert neutral["is_results"] and neutral["profit_sign"] == 0
    assert not extract("Board recommends a cash dividend of SAR 1 per share")["is_results"]


def test_reaction_study_finds_planted_move_and_direction():
    from src.research.reaction import run_reaction
    p = _prices(400, tickers=("A", "B", "C", "D", "E"), seed=3)
    rng = np.random.default_rng(0)
    p = p.sort_values(["ticker", "Date"]).reset_index(drop=True)
    p["Open"] = p["Close"].shift(1).fillna(p["Close"]); p["High"] = p[["Open", "Close"]].max(axis=1) * 1.01
    p["Low"] = p[["Open", "Close"]].min(axis=1) * 0.99; p["Volume"] = 1e6
    rows = []
    for i in rng.choice(np.arange(80, len(p) - 10), 120, replace=False):
        tk = p.at[i, "ticker"]
        if p.at[i - 1, "ticker"] != tk:
            continue
        s = rng.choice([1, -1])
        later = (p.index >= i) & (p["ticker"] == tk)
        p.loc[later, ["Open", "High", "Low", "Close"]] *= 1 + 0.03 * s
        p.loc[i, "Volume"] = 4e6
        rows.append({"ticker": tk, "published_at": (p.at[i, "Date"] + pd.Timedelta(hours=4)).tz_localize("UTC"),
                     "text": f"Net profit {'rose' if s > 0 else 'fell'} 20%", "body": "", "date_only": False})
    r = run_reaction(p, pd.DataFrame(rows))
    allv = r["visibility"][0]
    assert allv["move_z"]["p"] < 0.01 and allv["log_vol_ratio"]["p"] < 0.01
    assert r["spread"]["reaction_day"]["up_minus_down"] > 0.03 and r["spread"]["reaction_day"]["p"] < 0.01
