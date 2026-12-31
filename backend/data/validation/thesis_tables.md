# Results tables (generated 2026-12-31T11:15:12 UTC)

Panel: 1856 stock-days, 8 stocks, 2025-10-09 to 2026-12-29; market proxy: equal-weight mean of the universe; 19 configurations tried.

Data: Mubasher TDWL OHLC (data/processed/ohlc_tdwl.csv); Mubasher TDWL news and announcements, timestamps read as UTC (788 items); Brent, USD index, US 10y, VIX (data/macro_daily.csv); market_index.csv (1 rows)

News clock check (Riyadh time, 788 items): 9% between 00:00 and 06:00, 0% on Friday or Saturday, 9% in trading hours, 34% after the 15:00 cutoff; 5 date-only stamps placed at 23:59.

## Out-of-sample benchmark

| Model | Accuracy | Balanced acc. | AUC | Clustered p | Net Sharpe (10 bps) | Break-even cost (bps) |
| --- | --- | --- | --- | --- | --- | --- |
| random_forest:price | 54.8% | 54.8% | 0.555 | 0.000 | 1.39 | 19.5 |
| random_forest:price+macro+news | 54.6% | 54.5% | 0.554 | 0.000 | 0.94 | 17.2 |
| baseline:reversal | 54.8% | 54.7% | 0.553 | 0.001 | 1.27 | 14.3 |
| random_forest:price+macro | 54.3% | 54.2% | 0.553 | 0.002 | 0.70 | 14.1 |
| random_forest:price+news | 54.6% | 54.6% | 0.551 | 0.001 | 1.30 | 19.0 |
| gradient_boosting:price | 54.1% | 54.1% | 0.548 | 0.001 | 0.30 | 11.7 |
| gradient_boosting:price+news | 53.8% | 53.7% | 0.547 | 0.005 | 0.39 | 12.6 |
| logistic:price+macro | 53.6% | 53.5% | 0.537 | 0.000 | -1.91 | 5.1 |
| gradient_boosting:price+macro | 51.2% | 51.1% | 0.535 | 0.175 | -2.96 | 1.7 |
| gradient_boosting:price+macro+news | 52.0% | 51.9% | 0.534 | 0.049 | -3.27 | 1.1 |
| logistic:price+macro+news | 52.9% | 52.8% | 0.532 | 0.009 | -1.95 | 4.9 |
| logistic:price | 52.1% | 52.1% | 0.532 | 0.059 | 0.56 | 13.7 |
| logistic:price+news | 52.3% | 52.4% | 0.529 | 0.042 | 0.27 | 11.7 |
| baseline:majority | 49.5% | 50.0% | 0.500 | 0.500 | -1.34 | -0.0 |
| logistic:news | 48.9% | 49.3% | 0.497 | 0.695 | -3.91 | -10.5 |
| gradient_boosting:news | 48.8% | 49.3% | 0.492 | 0.714 | -4.09 | -4.8 |
| random_forest:news | 48.0% | 48.5% | 0.491 | 0.903 | n/a | n/a |
| baseline:momentum_20 | 48.4% | 48.6% | 0.485 | 0.832 | -3.09 | -17.9 |
| baseline:persistence | 44.7% | 44.8% | 0.447 | 1.000 | -7.24 | -14.3 |

## Sensitivity to design choices

| Dead zone | Embargo | Folds | Accuracy | Majority | AUC | Clustered p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00% | 1 | 5 | 52.1% | 50.5% | 0.532 | 0.059 |
| 0.00% | 1 | 8 | 51.9% | 50.5% | 0.536 | 0.098 |
| 0.00% | 5 | 5 | 51.3% | 50.5% | 0.533 | 0.176 |
| 0.00% | 5 | 8 | 51.3% | 50.5% | 0.534 | 0.153 |
| 0.25% | 1 | 5 | 52.6% | 50.4% | 0.543 | 0.086 |
| 0.25% | 1 | 8 | 53.1% | 50.4% | 0.549 | 0.036 |
| 0.25% | 5 | 5 | 53.2% | 50.4% | 0.546 | 0.049 |
| 0.25% | 5 | 8 | 53.1% | 50.4% | 0.547 | 0.043 |
| 0.50% | 1 | 5 | 52.8% | 51.3% | 0.533 | 0.433 |
| 0.50% | 1 | 8 | 52.8% | 51.3% | 0.536 | 0.445 |
| 0.50% | 5 | 5 | 53.0% | 51.3% | 0.534 | 0.440 |
| 0.50% | 5 | 8 | 52.0% | 51.3% | 0.533 | 0.563 |

## Statistical power

| Signal correlation | Detection rate | Mean AUC |
| --- | --- | --- |
| 0.00 | 36% | 0.532 |
| 0.02 | 36% | 0.531 |
| 0.04 | 52% | 0.533 |
| 0.06 | 52% | 0.535 |
| 0.08 | 66% | 0.538 |
| 0.10 | 56% | 0.539 |
| 0.15 | 88% | 0.553 |

## Positive control for the news path

| Tone matches next-day move | AUC price | AUC price+news | Gain | Clustered p |
| --- | --- | --- | --- | --- |
| 50% | 0.532 | 0.532 | -0.000 | 0.071 |
| 55% | 0.532 | 0.562 | +0.030 | 0.000 |
| 60% | 0.532 | 0.557 | +0.025 | 0.001 |

## Event study (236 stock-day events; p-values average events sharing a date)

| Events | n | Days -5 to -1 | Day 0 | Day +1 | Days +2 to +5 |
| --- | --- | --- | --- | --- | --- |
| all | 236 | 0.67% (p 0.011) | 0.12% (p 0.392) | 0.22% (p 0.048) | -0.10% (p 0.636) |
| evt_earnings | 42 | 0.89% (p 0.140) | -0.08% (p 0.798) | 0.09% (p 0.725) | -0.19% (p 0.542) |
| evt_oil | 12 | 1.06% (p 0.013) | 0.33% (p 0.376) | 0.14% (p 0.592) | 0.37% (p 0.501) |
| tone_positive | 27 | 0.70% (p 0.200) | 0.87% (p 0.134) | 0.10% (p 0.553) | -0.60% (p 0.142) |
| tone_negative | 4 | 0.58% (p 0.430) | -0.95% (p 0.311) | 0.19% (p 0.824) | 0.41% (p 0.459) |

## Examiner questions

| Question | Status | Evidence |
| --- | --- | --- |
| Is the data used for results real, sourced and dated? | pass | Datasets used for results (prices, macro, news) passed the provenance checks. |
| Were the earlier results built on synthetic data? | fail | legacy macro (repo): level series such as interest and unemployment rates show almost no persistence (mean lag-1 autocorrelation -0.06); real series are highly persistent, so these look randomly generated, no source or release date: publication lag cannot be enforced; legacy news (repo): 90% of texts share a sentence template once numbers are masked, no publication timestamp: cannot prove the news was public before the prediction, no source or URL: provenance cannot be verified |
| Did the earlier labels come from actual price moves? | fail | Stored labels of the earlier news dataset agree with the real next-day move on nan% of 0 matched rows (p = nan against 50%). |
| Could the model have trained on the future? | pass | 5 expanding walk-forward folds with a 1-day embargo; truncation test on price features passed. |
| Was every news item public before the prediction was made? | pass | 0 of 786 items fall after their decision cutoff. |
| Would the pipeline report skill on pure noise? | pass | Shuffled-label AUC 0.507; injected future feature raises AUC to 0.997, so leakage would be caught. |
| Does the model beat simple benchmarks? | warn | Best model random_forest:price: accuracy 0.548, AUC 0.555, date-clustered directional test p = 0.000. Best baseline baseline:reversal: accuracy 0.548. |
| Is the signal useful after trading costs and multiple testing? | warn | Net Sharpe at 10 bps 1.39; break-even cost 19.5 bps; deflated Sharpe probability 0.11 across 19 configurations. |
| Does performance hold across years and volatility regimes? | info | By year: 2026 0.548 |
| Do the conclusions depend on arbitrary design choices? | warn | 12 variants of dead zone, embargo and fold count; accuracy ranges 0.513 to 0.532; 3 of 12 variants show a significant date-clustered directional test. |
| Could the study detect a real effect if one existed? | info | A signal with correlation 0.15 to the forward excess return is detected in 88% of simulations (mean accuracy 0.537); weaker effects may go undetected. With no injected signal the price features alone pass in 36% of runs; this is a false-positive rate only if prices carry no signal, so a figure well above 5% means the real price pattern is being detected. |
| Which inputs drive the model, and is that stable? | info | Top features for random_forest:price: ret_1 (+0.0248), hl_range (+0.0221), dist_ma_20 (+0.0055); rank stability across folds (Spearman) 0.27. |
| Do macro variables add information? | info | See price versus price+macro rows with Diebold-Mariano tests. |
| Does news add information beyond prices? | info | See price versus price+news rows with Diebold-Mariano and McNemar tests. |
| You tried many configurations. Does anything survive a correction for that? | info | 19 configurations tested. Significant before correction: random_forest:price+macro+news, logistic:price+macro, random_forest:price, baseline:reversal, random_forest:price+news, gradient_boosting:price, random_forest:price+macro, gradient_boosting:price+news, logistic:price+macro+news, logistic:price+news, gradient_boosting:price+macro+news. After Holm correction: random_forest:price+macro+news, logistic:price+macro, random_forest:price, baseline:reversal, random_forest:price+news, gradient_boosting:price, random_forest:price+macro. |
| Is next-day simply the wrong horizon? | info | 1-day excess return: logistic AUC 0.532 (clustered p 0.06), reversal AUC 0.553; 3-day excess return: logistic AUC 0.540 (clustered p 0.21), reversal AUC 0.549; 5-day excess return: logistic AUC 0.518 (clustered p 0.13), reversal AUC 0.517. |
| Are the predicted probabilities meaningful? | info | logistic:price: expected calibration error 0.049; predictions span only 0.890 around 0.5, so the model is close to saying 'no idea' on every day. |
| Is the March prototype's training table safe to split at random? | fail | 101 rows on 70 stock-days. 57% of random-split test rows share a stock-day, and so the label and price features, with a training row; 90% of test rows are older than the newest training row. |
| If news did carry information, would this pipeline find it? | pass | Synthetic news on 30% of stock-days, fed through the real alignment and features: with uninformative tone the AUC gain is -0.000; with tone matching the next-day move 55% of the time the AUC gain is +0.030 (clustered p = 0.000); with tone matching the next-day move 60% of the time the AUC gain is +0.025 (clustered p = 0.001) |
| Do announcements move prices, and is anything left by the next day? | info | 236 stock-day events. Mean abnormal return on the day the item became public +0.12% (p = 0.392), the next day +0.22% (p = 0.0475), the five days before +0.67% (p = 0.0106); p-values average events that share a date. |
