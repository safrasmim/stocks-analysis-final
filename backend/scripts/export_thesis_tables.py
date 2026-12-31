"""
export_thesis_tables.py
Write the results-chapter tables straight from data/validation/validity_report.json,
so the numbers in the thesis are the numbers the Validity Lab shows.

    python scripts/export_thesis_tables.py                 # -> data/validation/thesis_tables.md
    python scripts/export_thesis_tables.py --report other.json --out tables.md
"""
import argparse
import json
from pathlib import Path


def pct(v, d=1):
    return "n/a" if v is None else f"{v * 100:.{d}f}%"


def num(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    here = Path(__file__).resolve().parent.parent / "data" / "validation"
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(here / "validity_report.json"))
    ap.add_argument("--out", default=str(here / "thesis_tables.md"))
    a = ap.parse_args()
    r = json.loads(Path(a.report).read_text(encoding="utf-8"))
    md = [f"# Results tables (generated {r['generated_at'][:19]} UTC)", ""]
    p = r["panel"]
    md += [f"Panel: {p['rows']} stock-days, {len(p['tickers'])} stocks, {p['start']} to {p['end']}; "
           f"market proxy: {p['market_proxy']}; {r['n_trials']} configurations tried.", ""]
    if r.get("data_sources"):
        md += ["Data: " + "; ".join(r["data_sources"].values()), ""]
    c = r.get("news_clock_check")
    if c and c.get("n"):
        md += [f"News clock check (Riyadh time, {c['n']} items): {c['share_00_06_riyadh']:.0%} between 00:00 and 06:00, "
               f"{c['share_fri_sat']:.0%} on Friday or Saturday, {c['share_in_trading_hours']:.0%} in trading hours, "
               f"{c['share_after_15_00_cutoff']:.0%} after the 15:00 cutoff; "
               f"{c.get('date_only_moved_to_23_59', 0)} date-only stamps placed at 23:59.", ""]

    md += ["## Out-of-sample benchmark", ""]
    rows = []
    for x in r["results"]:
        bt = x.get("backtest_10bps", {})
        rows.append([x["model"], pct(x["accuracy"]), pct(x.get("balanced_accuracy")), num(x["auc"]),
                     num(x["directional_clustered"]["p_value"]), num(bt.get("net_sharpe"), 2),
                     num(x.get("breakeven_cost_bps"), 1)])
    md += [table(["Model", "Accuracy", "Balanced acc.", "AUC", "Clustered p", "Net Sharpe (10 bps)",
                  "Break-even cost (bps)"], rows), ""]

    rb = r.get("robustness", {})
    if rb.get("sensitivity"):
        md += ["## Sensitivity to design choices", "",
               table(["Dead zone", "Embargo", "Folds", "Accuracy", "Majority", "AUC", "Clustered p"],
                     [[pct(x["dead_zone"], 2), x["embargo"], x["folds"], pct(x["accuracy"]),
                       pct(x["majority_rate"]), num(x["auc"]), num(x["pt_p"])] for x in rb["sensitivity"]]), ""]
    if rb.get("power"):
        md += ["## Statistical power", "",
               table(["Signal correlation", "Detection rate", "Mean AUC"],
                     [[num(x["signal_correlation"], 2), pct(x["detection_rate"], 0), num(x["mean_auc"])]
                      for x in rb["power"]]), ""]
    if rb.get("news_positive_control"):
        md += ["## Positive control for the news path", "",
               table(["Tone matches next-day move", "AUC price", "AUC price+news", "Gain", "Clustered p"],
                     [[pct(x["tone_accuracy"], 0), num(x["auc_price"]), num(x["auc_price+news"]),
                       f"{x['auc_gain']:+.3f}", num(x["clustered_p"])] for x in rb["news_positive_control"]]), ""]
    es = r.get("event_study")
    if es and es.get("n_events"):
        md += [f"## Event study ({es['n_events']} stock-day events; p-values average events sharing a date)", ""]
        rows = []
        for x in es["table"]:
            cells = [x["group"], x["n_events"]]
            for w in ("pre", "day0", "next", "drift"):
                c = x[f"{w}_date_clustered"]
                cells.append(f"{pct(c.get('mean'), 2)} (p {num(c.get('p'))})")
            rows.append(cells)
        md += [table(["Events", "n", "Days -5 to -1", "Day 0", "Day +1", "Days +2 to +5"], rows), ""]
    md += ["## Examiner questions", "",
           table(["Question", "Status", "Evidence"],
                 [[q["question"], q["status"], q["evidence"].replace("|", "/")] for q in r["examiner_questions"]]), ""]
    Path(a.out).write_text("\n".join(md), encoding="utf-8")
    print("Saved", a.out)


if __name__ == "__main__":
    main()
