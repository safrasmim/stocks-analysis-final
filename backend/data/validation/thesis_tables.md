# Results tables (generated 2027-01-01T17:30:37 UTC)

Panel: 60651 stock-days, 32 stocks, 2018-01-29 to 2026-12-29; market proxy: equal-weight mean of the universe; 25 configurations tried.

Data: Yahoo daily prices (stock_prices_full.csv); Mubasher TDWL news and announcements, timestamps read as UTC (2906 items); Brent, USD index, US 10y, VIX (data/macro_daily.csv); TASI index unavailable (download empty); market proxy is the equal-weight mean of the stocks

News clock check (Riyadh time, 2906 items): 11% between 00:00 and 06:00, 0% on Friday or Saturday, 8% in trading hours, 33% after the 15:00 cutoff; 20 date-only stamps placed at 23:59.

## Out-of-sample benchmark

| Model | Accuracy | Balanced acc. | AUC | Clustered p | Net Sharpe (10 bps) | Break-even cost (bps) |
| --- | --- | --- | --- | --- | --- | --- |
| baseline:reversal | 50.8% | 51.4% | 0.516 | 0.000 | -3.79 | 1.2 |
| random_forest:price+finbert | 54.8% | 50.0% | 0.513 | 0.425 | 0.57 | 31.1 |
| random_forest:price+news | 54.9% | 50.1% | 0.513 | 0.400 | 0.61 | 36.7 |
| random_forest:price | 54.8% | 50.1% | 0.512 | 0.399 | 0.66 | 27.8 |
| logistic:price+macro | 54.8% | 50.1% | 0.512 | 0.338 | 0.55 | 31.9 |
| random_forest:price+macro+news | 54.9% | 50.1% | 0.512 | 0.392 | 0.56 | 43.5 |
| random_forest:price+macro | 54.8% | 50.0% | 0.512 | 0.415 | 0.61 | 41.2 |
| logistic:price+macro+news | 54.8% | 50.1% | 0.511 | 0.326 | 0.53 | 29.8 |
| logistic:price | 54.8% | 50.1% | 0.511 | 0.401 | 0.56 | 40.4 |
| logistic:price+news | 54.8% | 50.1% | 0.511 | 0.392 | 0.56 | 37.7 |
| logistic:price+finbert | 54.7% | 50.0% | 0.511 | 0.474 | 0.54 | 35.3 |
| gradient_boosting:price+finbert | 54.8% | 50.1% | 0.510 | 0.330 | 0.43 | 14.8 |
| gradient_boosting:price+news | 54.8% | 50.1% | 0.510 | 0.329 | 0.45 | 19.6 |
| gradient_boosting:price | 54.8% | 50.1% | 0.509 | 0.354 | 0.44 | 15.3 |
| gradient_boosting:price+macro+news | 54.7% | 50.1% | 0.506 | 0.360 | 0.22 | 13.3 |
| gradient_boosting:price+macro | 54.7% | 50.1% | 0.506 | 0.365 | 0.19 | 13.0 |
| baseline:majority | 54.8% | 50.0% | 0.500 | 0.457 | 0.77 | 202.0 |
| baseline:momentum_20 | 49.6% | 49.6% | 0.496 | 0.882 | -0.96 | -3.4 |
| logistic:news | 54.8% | 50.0% | 0.494 | 0.452 | -0.15 | 6.2 |
| gradient_boosting:finbert | 54.8% | 50.0% | 0.492 | 0.456 | 0.19 | 13.5 |
| gradient_boosting:news | 54.8% | 50.0% | 0.492 | 0.457 | 0.29 | 21.8 |
| logistic:finbert | 54.7% | 49.9% | 0.491 | 0.525 | 0.32 | 21.5 |
| random_forest:news | 54.8% | 50.0% | 0.491 | 0.457 | 0.77 | 202.0 |
| random_forest:finbert | 54.7% | 49.9% | 0.490 | 0.547 | -0.69 | 1.2 |
| baseline:persistence | 48.1% | 48.4% | 0.484 | 1.000 | -4.86 | -1.2 |

## Sensitivity to design choices

| Dead zone | Embargo | Folds | Accuracy | Majority | AUC | Clustered p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00% | 1 | 5 | 54.8% | 54.8% | 0.511 | 0.401 |
| 0.00% | 1 | 8 | 54.8% | 54.8% | 0.512 | 0.432 |
| 0.00% | 5 | 5 | 54.8% | 54.8% | 0.511 | 0.407 |
| 0.00% | 5 | 8 | 54.8% | 54.8% | 0.512 | 0.429 |
| 0.25% | 1 | 5 | 54.2% | 54.2% | 0.511 | 0.930 |
| 0.25% | 1 | 8 | 54.2% | 54.2% | 0.512 | 0.931 |
| 0.25% | 5 | 5 | 54.2% | 54.2% | 0.511 | 0.932 |
| 0.25% | 5 | 8 | 54.2% | 54.2% | 0.512 | 0.935 |
| 0.50% | 1 | 5 | 53.9% | 53.9% | 0.510 | 0.968 |
| 0.50% | 1 | 8 | 53.9% | 53.9% | 0.511 | 0.972 |
| 0.50% | 5 | 5 | 53.9% | 53.9% | 0.510 | 0.968 |
| 0.50% | 5 | 8 | 53.8% | 53.9% | 0.511 | 0.973 |

## Statistical power

| Signal correlation | Detection rate | Mean AUC |
| --- | --- | --- |
| 0.00 | 0% | 0.511 |
| 0.02 | 0% | 0.512 |
| 0.04 | 0% | 0.515 |
| 0.06 | 0% | 0.519 |
| 0.08 | 4% | 0.525 |
| 0.10 | 64% | 0.530 |
| 0.15 | 100% | 0.545 |

## Positive control for the news path

| Tone matches next-day move | AUC price | AUC price+news | Gain | Clustered p |
| --- | --- | --- | --- | --- |
| 50% | 0.511 | 0.511 | -0.000 | 0.397 |
| 55% | 0.511 | 0.527 | +0.016 | 0.013 |
| 60% | 0.511 | 0.557 | +0.046 | 0.000 |

## Event study (2285 stock-day events; p-values average events sharing a date)

| Events | n | Days -5 to -1 | Day 0 | Day +1 | Days +2 to +5 |
| --- | --- | --- | --- | --- | --- |
| all | 2285 | 0.50% (p 0.019) | 0.16% (p 0.100) | -0.12% (p 0.077) | 0.15% (p 0.634) |
| evt_earnings | 716 | 0.65% (p 0.082) | 0.35% (p 0.104) | -0.25% (p 0.122) | -0.13% (p 0.431) |
| evt_dividend | 40 | 0.45% (p 0.546) | 0.47% (p 0.181) | 0.01% (p 0.977) | -0.08% (p 0.887) |
| evt_oil | 113 | 0.50% (p 0.074) | 0.42% (p 0.085) | 0.18% (p 0.307) | -0.12% (p 0.701) |
| tone_positive | 110 | 0.32% (p 0.515) | 0.24% (p 0.448) | -0.16% (p 0.320) | -0.53% (p 0.132) |
| tone_negative | 20 | 8.19% (p 0.377) | -1.13% (p 0.186) | -0.98% (p 0.204) | -5.03% (p 0.186) |

## Is news visible on the day it lands? (2305 news days against 49820 quiet days; p compares days of the same date)

| Group | n | Move size (vol units) | Opening jump | Range vs median | Volume vs median |
| --- | --- | --- | --- | --- | --- |
| all items | 2305 | 1.00 vs 0.73 (p 0.000) | 0.56 vs 0.28 (p 0.000) | 1.33 vs 1.11 (p 0.000) | 1.12x vs 0.98x (p 0.000) |
| results | 509 | 1.43 vs 0.73 (p 0.000) | 0.89 vs 0.27 (p 0.000) | 1.71 vs 1.18 (p 0.000) | 1.59x vs 0.86x (p 0.000) |
| other items | 1796 | 0.88 vs 0.72 (p 0.002) | 0.46 vs 0.28 (p 0.001) | 1.22 vs 1.11 (p 0.000) | 1.01x vs 0.98x (p 0.000) |
| timing: pre_open | 1308 | 1.08 vs 0.73 (p 0.000) | 0.60 vs 0.28 (p 0.000) | 1.41 vs 1.12 (p 0.000) | 1.21x vs 0.97x (p 0.000) |
| timing: in_session | 149 | 0.67 vs 0.69 (p 0.939) | n/a | 1.04 vs 1.03 (p 0.595) | 0.84x vs 0.86x (p 0.674) |
| timing: after_close | 848 | 0.93 vs 0.72 (p 0.000) | 0.50 vs 0.28 (p 0.000) | 1.27 vs 1.13 (p 0.000) | 1.05x vs 0.91x (p 0.000) |

## Examiner questions

| Question | Status | Evidence |
| --- | --- | --- |
| Is the data used for results real, sourced and dated? | pass | Datasets used for results (prices, macro, news) passed the provenance checks. |
| Were the earlier results built on synthetic data? | fail | legacy macro (repo): level series such as interest and unemployment rates show almost no persistence (mean lag-1 autocorrelation -0.06); real series are highly persistent, so these look randomly generated, no source or release date: publication lag cannot be enforced; legacy news (repo): 90% of texts share a sentence template once numbers are masked, no publication timestamp: cannot prove the news was public before the prediction, no source or URL: provenance cannot be verified |
| Did the earlier labels come from actual price moves? | fail | Stored labels of the earlier news dataset agree with the real next-day move on 48.5% of 1199 matched rows (p = 0.30 against 50%). |
| Could the model have trained on the future? | pass | 5 expanding walk-forward folds with a 1-day embargo; truncation test on price features passed. |
| Was every news item public before the prediction was made? | pass | 0 of 2902 items fall after their decision cutoff. |
| Would the pipeline report skill on pure noise? | pass | Shuffled-label AUC 0.502; injected future feature raises AUC to 0.996, so leakage would be caught. |
| Does the model beat simple benchmarks? | warn | Best model random_forest:price+finbert: accuracy 0.548, AUC 0.513, date-clustered directional test p = 0.425. Best baseline baseline:majority: accuracy 0.548. |
| Is the signal useful after trading costs and multiple testing? | warn | Net Sharpe at 10 bps 0.57; break-even cost 31.1 bps; deflated Sharpe probability 0.11 across 25 configurations. |
| Does performance hold across years and volatility regimes? | info | By year: 2021 0.540, 2022 0.544, 2023 0.565, 2024 0.570, 2025 0.541, 2026 0.526 |
| Do the conclusions depend on arbitrary design choices? | pass | 12 variants of dead zone, embargo and fold count; accuracy ranges 0.538 to 0.548; 0 of 12 variants show a significant date-clustered directional test. |
| Could the study detect a real effect if one existed? | info | A signal with correlation 0.15 to the forward excess return is detected in 100% of simulations (mean accuracy 0.553); weaker effects may go undetected. With no injected signal the price features alone pass in 0% of runs; this is a false-positive rate only if prices carry no signal, so a figure well above 5% means the real price pattern is being detected. |
| Which inputs drive the model, and is that stable? | info | Top features for random_forest:price+finbert: dist_ma_20 (+0.0046), ret_1 (+0.0044), volume_z_20 (+0.0019); rank stability across folds (Spearman) 0.17. |
| Do macro variables add information? | info | See price versus price+macro rows with Diebold-Mariano tests. |
| Does news add information beyond prices? | info | See price versus price+news rows with Diebold-Mariano and McNemar tests. |
| Would a finance language model instead of a word list change the news result? | info | Same news scored by FinBERT (ProsusAI/finbert, 100% of 2906 items scored): logistic price+FinBERT AUC 0.511 against 0.511 for price alone; Diebold-Mariano p = 0.000 (worse log loss). |
| You tried many configurations. Does anything survive a correction for that? | info | 25 configurations tested. Significant before correction: baseline:reversal. After Holm correction: baseline:reversal. |
| Is next-day simply the wrong horizon? | info | 1-day excess return: logistic AUC 0.511 (clustered p 0.40), reversal AUC 0.516; 3-day excess return: logistic AUC 0.514 (clustered p 0.20), reversal AUC 0.514; 5-day excess return: logistic AUC 0.508 (clustered p 0.29), reversal AUC 0.509. |
| Are the predicted probabilities meaningful? | info | logistic:price: expected calibration error 0.010; predictions span only 0.739 around 0.5, so the model is close to saying 'no idea' on every day. |
| Is the March prototype's training table safe to split at random? | fail | 101 rows on 70 stock-days. 57% of random-split test rows share a stock-day, and so the label and price features, with a training row; 90% of test rows are older than the newest training row. |
| If news did carry information, would this pipeline find it? | pass | Synthetic news on 30% of stock-days, fed through the real alignment and features: with uninformative tone the AUC gain is -0.000; with tone matching the next-day move 55% of the time the AUC gain is +0.016 (clustered p = 0.013); with tone matching the next-day move 60% of the time the AUC gain is +0.046 (clustered p = 0.000) |
| Do announcements move prices, and is anything left by the next day? | info | 2285 stock-day events. Mean abnormal return on the day the item became public +0.16% (p = 0.0996), the next day -0.12% (p = 0.0765), the five days before +0.50% (p = 0.0187); p-values average events that share a date. |
| Is news visible in prices at all, even if it does not predict the next day? | info | 2305 news days. Size of the excess move, in units of the stock's own volatility, 1.00 on news days against 0.73 on quiet days of the same dates (p = 1.66e-07); volume 1.12x its recent median against 0.98x (p = 7.91e-26). Results with the profit direction in the text: 2; too few to compare. |
