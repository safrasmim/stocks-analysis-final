# Results tables (generated 2026-12-31T12:20:37 UTC)

Panel: 1856 stock-days, 8 stocks, 2025-10-09 to 2026-12-29; market proxy: equal-weight mean of the universe; 19 configurations tried.

Data: Mubasher TDWL OHLC (data/processed/ohlc_tdwl.csv); 5 opening gaps beyond the 10% daily limit back-adjusted: 1120 2026-07-05 x0.6554, 1150 2026-07-05 x0.855, 1211 2026-07-05 x0.8305, 4110 2026-07-05 x1.1378, 4325 2026-07-05 x1.1389; Mubasher TDWL news and announcements, timestamps read as UTC (791 items); Brent, USD index, US 10y, VIX (data/macro_daily.csv); market_index.csv (1 rows)

News clock check (Riyadh time, 791 items): 9% between 00:00 and 06:00, 0% on Friday or Saturday, 9% in trading hours, 34% after the 15:00 cutoff; 5 date-only stamps placed at 23:59.

## Out-of-sample benchmark

| Model | Accuracy | Balanced acc. | AUC | Clustered p | Net Sharpe (10 bps) | Break-even cost (bps) |
| --- | --- | --- | --- | --- | --- | --- |
| baseline:reversal | 54.6% | 54.6% | 0.551 | 0.001 | 0.34 | 10.7 |
| random_forest:price+macro+news | 54.2% | 54.1% | 0.550 | 0.002 | -1.04 | 6.6 |
| random_forest:price+macro | 53.0% | 52.9% | 0.549 | 0.025 | -0.96 | 6.9 |
| random_forest:price+news | 54.2% | 54.2% | 0.549 | 0.002 | -0.56 | 8.2 |
| random_forest:price | 54.7% | 54.7% | 0.548 | 0.002 | -0.98 | 7.0 |
| gradient_boosting:price+news | 53.2% | 53.2% | 0.539 | 0.017 | -1.33 | 6.4 |
| gradient_boosting:price | 53.8% | 53.8% | 0.538 | 0.006 | -1.84 | 4.8 |
| logistic:price+macro+news | 52.6% | 52.5% | 0.535 | 0.005 | -3.64 | 0.7 |
| logistic:price+macro | 53.3% | 53.2% | 0.534 | 0.004 | -3.20 | 2.2 |
| logistic:price+news | 52.1% | 52.2% | 0.530 | 0.048 | -1.84 | 5.2 |
| logistic:price | 52.0% | 52.0% | 0.529 | 0.070 | -1.62 | 5.6 |
| gradient_boosting:price+macro+news | 52.1% | 52.0% | 0.528 | 0.076 | -2.81 | 2.5 |
| gradient_boosting:price+macro | 50.8% | 50.7% | 0.526 | 0.309 | -4.06 | -0.5 |
| baseline:majority | 49.5% | 50.0% | 0.500 | 0.500 | -1.34 | 0.0 |
| baseline:momentum_20 | 49.6% | 49.8% | 0.497 | 0.548 | -2.68 | -12.0 |
| logistic:news | 48.9% | 49.3% | 0.497 | 0.695 | -3.91 | -10.5 |
| gradient_boosting:news | 48.8% | 49.3% | 0.492 | 0.714 | -4.09 | -4.8 |
| random_forest:news | 48.0% | 48.5% | 0.491 | 0.903 | n/a | n/a |
| baseline:persistence | 44.9% | 44.9% | 0.449 | 1.000 | -9.91 | -10.7 |

## Sensitivity to design choices

| Dead zone | Embargo | Folds | Accuracy | Majority | AUC | Clustered p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00% | 1 | 5 | 52.0% | 50.5% | 0.529 | 0.070 |
| 0.00% | 1 | 8 | 52.1% | 50.5% | 0.527 | 0.051 |
| 0.00% | 5 | 5 | 51.7% | 50.5% | 0.528 | 0.105 |
| 0.00% | 5 | 8 | 53.0% | 50.5% | 0.528 | 0.010 |
| 0.25% | 1 | 5 | 51.8% | 50.3% | 0.539 | 0.090 |
| 0.25% | 1 | 8 | 51.9% | 50.3% | 0.538 | 0.154 |
| 0.25% | 5 | 5 | 52.0% | 50.3% | 0.540 | 0.109 |
| 0.25% | 5 | 8 | 53.0% | 50.3% | 0.537 | 0.021 |
| 0.50% | 1 | 5 | 50.6% | 51.2% | 0.524 | 0.512 |
| 0.50% | 1 | 8 | 51.5% | 51.2% | 0.524 | 0.410 |
| 0.50% | 5 | 5 | 51.5% | 51.2% | 0.524 | 0.421 |
| 0.50% | 5 | 8 | 50.9% | 51.2% | 0.521 | 0.473 |

## Statistical power

| Signal correlation | Detection rate | Mean AUC |
| --- | --- | --- |
| 0.00 | 34% | 0.529 |
| 0.02 | 26% | 0.528 |
| 0.04 | 44% | 0.531 |
| 0.06 | 38% | 0.534 |
| 0.08 | 60% | 0.540 |
| 0.10 | 70% | 0.542 |
| 0.15 | 96% | 0.562 |

## Positive control for the news path

| Tone matches next-day move | AUC price | AUC price+news | Gain | Clustered p |
| --- | --- | --- | --- | --- |
| 50% | 0.529 | 0.528 | -0.001 | 0.119 |
| 55% | 0.529 | 0.562 | +0.033 | 0.002 |
| 60% | 0.529 | 0.557 | +0.028 | 0.009 |

## Event study (236 stock-day events; p-values average events sharing a date)

| Events | n | Days -5 to -1 | Day 0 | Day +1 | Days +2 to +5 |
| --- | --- | --- | --- | --- | --- |
| all | 236 | 0.57% (p 0.004) | 0.06% (p 0.646) | 0.17% (p 0.092) | -0.19% (p 0.307) |
| evt_earnings | 42 | 0.45% (p 0.306) | -0.12% (p 0.675) | 0.05% (p 0.842) | -0.67% (p 0.047) |
| evt_oil | 12 | 1.09% (p 0.009) | 0.12% (p 0.590) | 0.12% (p 0.646) | 0.35% (p 0.533) |
| tone_positive | 27 | 0.59% (p 0.259) | 0.33% (p 0.234) | 0.05% (p 0.746) | -0.68% (p 0.045) |
| tone_negative | 4 | 0.75% (p 0.293) | -1.00% (p 0.286) | 0.20% (p 0.814) | -0.34% (p 0.811) |

## Examiner questions

| Question | Status | Evidence |
| --- | --- | --- |
| Is the data used for results real, sourced and dated? | pass | Datasets used for results (prices, macro, news) passed the provenance checks. |
| Were the earlier results built on synthetic data? | fail | legacy macro (repo): level series such as interest and unemployment rates show almost no persistence (mean lag-1 autocorrelation -0.06); real series are highly persistent, so these look randomly generated, no source or release date: publication lag cannot be enforced; legacy news (repo): 90% of texts share a sentence template once numbers are masked, no publication timestamp: cannot prove the news was public before the prediction, no source or URL: provenance cannot be verified |
| Did the earlier labels come from actual price moves? | fail | Stored labels of the earlier news dataset agree with the real next-day move on nan% of 0 matched rows (p = nan against 50%). |
| Could the model have trained on the future? | pass | 5 expanding walk-forward folds with a 1-day embargo; truncation test on price features passed. |
| Was every news item public before the prediction was made? | pass | 0 of 789 items fall after their decision cutoff. |
| Would the pipeline report skill on pure noise? | pass | Shuffled-label AUC 0.504; injected future feature raises AUC to 0.997, so leakage would be caught. |
| Does the model beat simple benchmarks? | warn | Best model random_forest:price+macro+news: accuracy 0.542, AUC 0.550, date-clustered directional test p = 0.002. Best baseline baseline:reversal: accuracy 0.546. |
| Is the signal useful after trading costs and multiple testing? | warn | Net Sharpe at 10 bps -1.04; break-even cost 6.6 bps; deflated Sharpe probability 0.00 across 19 configurations. |
| Does performance hold across years and volatility regimes? | info | By year: 2026 0.542 |
| Do the conclusions depend on arbitrary design choices? | warn | 12 variants of dead zone, embargo and fold count; accuracy ranges 0.506 to 0.530; 2 of 12 variants show a significant date-clustered directional test. |
| Could the study detect a real effect if one existed? | info | A signal with correlation 0.15 to the forward excess return is detected in 96% of simulations (mean accuracy 0.544); weaker effects may go undetected. With no injected signal the price features alone pass in 34% of runs; this is a false-positive rate only if prices carry no signal, so a figure well above 5% means the real price pattern is being detected. |
| Which inputs drive the model, and is that stable? | info | Top features for random_forest:price+macro+news: ret_1 (+0.0206), hl_range (+0.0171), usd_index_ret_5 (+0.0113); rank stability across folds (Spearman) 0.16. |
| Do macro variables add information? | info | See price versus price+macro rows with Diebold-Mariano tests. |
| Does news add information beyond prices? | info | See price versus price+news rows with Diebold-Mariano and McNemar tests. |
| You tried many configurations. Does anything survive a correction for that? | info | 19 configurations tested. Significant before correction: baseline:reversal, random_forest:price+macro+news, random_forest:price, random_forest:price+news, logistic:price+macro, logistic:price+macro+news, gradient_boosting:price, gradient_boosting:price+news, random_forest:price+macro, logistic:price+news. After Holm correction: baseline:reversal, random_forest:price+macro+news, random_forest:price, random_forest:price+news. |
| Is next-day simply the wrong horizon? | info | 1-day excess return: logistic AUC 0.529 (clustered p 0.07), reversal AUC 0.551; 3-day excess return: logistic AUC 0.532 (clustered p 0.05), reversal AUC 0.545; 5-day excess return: logistic AUC 0.530 (clustered p 0.20), reversal AUC 0.510. |
| Are the predicted probabilities meaningful? | info | logistic:price: expected calibration error 0.038; predictions span only 0.524 around 0.5, so the model is close to saying 'no idea' on every day. |
| Is the March prototype's training table safe to split at random? | fail | 101 rows on 70 stock-days. 57% of random-split test rows share a stock-day, and so the label and price features, with a training row; 90% of test rows are older than the newest training row. |
| If news did carry information, would this pipeline find it? | pass | Synthetic news on 30% of stock-days, fed through the real alignment and features: with uninformative tone the AUC gain is -0.001; with tone matching the next-day move 55% of the time the AUC gain is +0.033 (clustered p = 0.002); with tone matching the next-day move 60% of the time the AUC gain is +0.028 (clustered p = 0.009) |
| Do announcements move prices, and is anything left by the next day? | info | 236 stock-day events. Mean abnormal return on the day the item became public +0.06% (p = 0.646), the next day +0.17% (p = 0.0917), the five days before +0.57% (p = 0.00413); p-values average events that share a date. |
