# Results tables (generated 2026-12-31T14:28:31 UTC)

Panel: 15640 stock-days, 8 stocks, 2018-01-29 to 2026-12-30; market proxy: equal-weight mean of the universe; 19 configurations tried.

Data: Yahoo daily prices (stock_prices_full.csv); Mubasher TDWL news and announcements, timestamps read as UTC (838 items); Brent, USD index, US 10y, VIX (data/macro_daily.csv); market_index.csv (1 rows)

News clock check (Riyadh time, 838 items): 11% between 00:00 and 06:00, 0% on Friday or Saturday, 9% in trading hours, 33% after the 15:00 cutoff; 5 date-only stamps placed at 23:59.

## Out-of-sample benchmark

| Model | Accuracy | Balanced acc. | AUC | Clustered p | Net Sharpe (10 bps) | Break-even cost (bps) |
| --- | --- | --- | --- | --- | --- | --- |
| baseline:reversal | 51.6% | 52.0% | 0.524 | 0.000 | -2.38 | 2.5 |
| logistic:price+news | 52.9% | 50.3% | 0.515 | 0.257 | -1.19 | 2.5 |
| gradient_boosting:price+news | 52.7% | 50.4% | 0.515 | 0.176 | -1.07 | 4.9 |
| gradient_boosting:price | 52.8% | 50.5% | 0.515 | 0.144 | -1.25 | 4.2 |
| logistic:price+macro+news | 52.8% | 50.3% | 0.515 | 0.237 | -0.96 | 3.5 |
| logistic:price | 52.9% | 50.3% | 0.514 | 0.289 | -1.18 | 2.2 |
| logistic:price+macro | 52.9% | 50.4% | 0.514 | 0.231 | -0.94 | 3.4 |
| random_forest:price | 53.3% | 50.6% | 0.512 | 0.105 | -0.88 | 4.9 |
| random_forest:price+news | 53.3% | 50.4% | 0.512 | 0.155 | -0.53 | 6.6 |
| gradient_boosting:price+macro+news | 52.6% | 50.2% | 0.511 | 0.294 | -1.21 | 3.8 |
| random_forest:price+macro | 53.3% | 50.5% | 0.511 | 0.135 | -0.63 | 6.0 |
| gradient_boosting:price+macro | 52.6% | 50.3% | 0.510 | 0.262 | -1.33 | 3.3 |
| random_forest:price+macro+news | 53.2% | 50.3% | 0.509 | 0.225 | -0.80 | 4.9 |
| baseline:majority | 53.2% | 50.0% | 0.500 | 0.443 | 0.44 | 229.0 |
| baseline:momentum_20 | 49.8% | 49.7% | 0.497 | 0.726 | -0.78 | -2.2 |
| logistic:news | 53.1% | 49.9% | 0.490 | 0.489 | -0.78 | -5.3 |
| gradient_boosting:news | 53.0% | 49.8% | 0.488 | 0.570 | -0.69 | 0.0 |
| random_forest:news | 53.2% | 50.0% | 0.488 | 0.443 | 0.14 | 19.1 |
| baseline:persistence | 47.4% | 47.6% | 0.476 | 1.000 | -3.99 | -2.5 |

## Sensitivity to design choices

| Dead zone | Embargo | Folds | Accuracy | Majority | AUC | Clustered p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00% | 1 | 5 | 52.9% | 53.2% | 0.514 | 0.289 |
| 0.00% | 1 | 8 | 52.9% | 53.2% | 0.516 | 0.311 |
| 0.00% | 5 | 5 | 52.9% | 53.2% | 0.514 | 0.282 |
| 0.00% | 5 | 8 | 52.9% | 53.2% | 0.516 | 0.273 |
| 0.25% | 1 | 5 | 52.4% | 53.0% | 0.519 | 0.881 |
| 0.25% | 1 | 8 | 52.5% | 53.0% | 0.521 | 0.869 |
| 0.25% | 5 | 5 | 52.4% | 53.0% | 0.519 | 0.880 |
| 0.25% | 5 | 8 | 52.5% | 53.0% | 0.521 | 0.877 |
| 0.50% | 1 | 5 | 52.6% | 53.2% | 0.508 | 0.989 |
| 0.50% | 1 | 8 | 52.2% | 53.2% | 0.509 | 0.997 |
| 0.50% | 5 | 5 | 52.7% | 53.2% | 0.507 | 0.968 |
| 0.50% | 5 | 8 | 52.3% | 53.2% | 0.510 | 0.992 |

## Statistical power

| Signal correlation | Detection rate | Mean AUC |
| --- | --- | --- |
| 0.00 | 0% | 0.514 |
| 0.02 | 6% | 0.516 |
| 0.04 | 28% | 0.519 |
| 0.06 | 62% | 0.525 |
| 0.08 | 100% | 0.532 |
| 0.10 | 100% | 0.538 |
| 0.15 | 100% | 0.556 |

## Positive control for the news path

| Tone matches next-day move | AUC price | AUC price+news | Gain | Clustered p |
| --- | --- | --- | --- | --- |
| 50% | 0.514 | 0.515 | +0.001 | 0.184 |
| 55% | 0.514 | 0.521 | +0.007 | 0.063 |
| 60% | 0.514 | 0.550 | +0.036 | 0.000 |

## Event study (604 stock-day events; p-values average events sharing a date)

| Events | n | Days -5 to -1 | Day 0 | Day +1 | Days +2 to +5 |
| --- | --- | --- | --- | --- | --- |
| all | 604 | 0.32% (p 0.025) | 0.19% (p 0.207) | -0.09% (p 0.395) | -0.29% (p 0.019) |
| evt_earnings | 160 | 0.43% (p 0.118) | 0.32% (p 0.440) | -0.21% (p 0.482) | -0.20% (p 0.416) |
| evt_dividend | 16 | 0.37% (p 0.284) | 0.36% (p 0.235) | 0.23% (p 0.346) | 0.24% (p 0.678) |
| evt_oil | 50 | 0.07% (p 0.781) | 0.23% (p 0.075) | 0.11% (p 0.483) | 0.05% (p 0.842) |
| tone_positive | 41 | 0.84% (p 0.113) | 0.32% (p 0.177) | 0.08% (p 0.598) | 0.07% (p 0.845) |
| tone_negative | 4 | 0.85% (p 0.370) | -0.97% (p 0.302) | 0.24% (p 0.786) | 2.13% (p 0.240) |

## Examiner questions

| Question | Status | Evidence |
| --- | --- | --- |
| Is the data used for results real, sourced and dated? | pass | Datasets used for results (prices, macro, news) passed the provenance checks. |
| Were the earlier results built on synthetic data? | fail | legacy macro (repo): level series such as interest and unemployment rates show almost no persistence (mean lag-1 autocorrelation -0.06); real series are highly persistent, so these look randomly generated, no source or release date: publication lag cannot be enforced; legacy news (repo): 90% of texts share a sentence template once numbers are masked, no publication timestamp: cannot prove the news was public before the prediction, no source or URL: provenance cannot be verified |
| Did the earlier labels come from actual price moves? | fail | Stored labels of the earlier news dataset agree with the real next-day move on 48.5% of 1199 matched rows (p = 0.30 against 50%). |
| Could the model have trained on the future? | pass | 5 expanding walk-forward folds with a 1-day embargo; truncation test on price features passed. |
| Was every news item public before the prediction was made? | pass | 0 of 838 items fall after their decision cutoff. |
| Would the pipeline report skill on pure noise? | pass | Shuffled-label AUC 0.497; injected future feature raises AUC to 0.995, so leakage would be caught. |
| Does the model beat simple benchmarks? | warn | Best model logistic:price+news: accuracy 0.529, AUC 0.515, date-clustered directional test p = 0.257. Best baseline baseline:majority: accuracy 0.532. |
| Is the signal useful after trading costs and multiple testing? | warn | Net Sharpe at 10 bps -1.19; break-even cost 2.5 bps; deflated Sharpe probability 0.00 across 19 configurations. |
| Does performance hold across years and volatility regimes? | info | By year: 2021 0.514, 2022 0.515, 2023 0.530, 2024 0.556, 2025 0.531, 2026 0.519 |
| Do the conclusions depend on arbitrary design choices? | pass | 12 variants of dead zone, embargo and fold count; accuracy ranges 0.522 to 0.529; 0 of 12 variants show a significant date-clustered directional test. |
| Could the study detect a real effect if one existed? | info | A signal with correlation 0.08 to the forward excess return is detected in 100% of simulations (mean accuracy 0.536); weaker effects may go undetected. With no injected signal the price features alone pass in 0% of runs; this is a false-positive rate only if prices carry no signal, so a figure well above 5% means the real price pattern is being detected. |
| Which inputs drive the model, and is that stable? | info | Top features for logistic:price+news: dist_ma_20 (+0.0095), ret_1 (+0.0054), ret_5 (+0.0048); rank stability across folds (Spearman) 0.15. |
| Do macro variables add information? | info | See price versus price+macro rows with Diebold-Mariano tests. |
| Does news add information beyond prices? | info | See price versus price+news rows with Diebold-Mariano and McNemar tests. |
| You tried many configurations. Does anything survive a correction for that? | info | 19 configurations tested. Significant before correction: baseline:reversal. After Holm correction: baseline:reversal. |
| Is next-day simply the wrong horizon? | info | 1-day excess return: logistic AUC 0.514 (clustered p 0.29), reversal AUC 0.524; 3-day excess return: logistic AUC 0.523 (clustered p 0.13), reversal AUC 0.518; 5-day excess return: logistic AUC 0.513 (clustered p 0.42), reversal AUC 0.511. |
| Are the predicted probabilities meaningful? | info | logistic:price: expected calibration error 0.015; predictions span only 0.366 around 0.5, so the model is close to saying 'no idea' on every day. |
| Is the March prototype's training table safe to split at random? | fail | 101 rows on 70 stock-days. 57% of random-split test rows share a stock-day, and so the label and price features, with a training row; 90% of test rows are older than the newest training row. |
| If news did carry information, would this pipeline find it? | pass | Synthetic news on 30% of stock-days, fed through the real alignment and features: with uninformative tone the AUC gain is +0.001; with tone matching the next-day move 55% of the time the AUC gain is +0.007 (clustered p = 0.063); with tone matching the next-day move 60% of the time the AUC gain is +0.036 (clustered p = 0.000) |
| Do announcements move prices, and is anything left by the next day? | info | 604 stock-day events. Mean abnormal return on the day the item became public +0.19% (p = 0.207), the next day -0.09% (p = 0.395), the five days before +0.32% (p = 0.0249); p-values average events that share a date. |
