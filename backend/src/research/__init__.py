"""
research
========
Research-grade evaluation framework for the Tadawul news + macro stock
movement study.  Every module here exists to answer a question an examiner
could ask about validity:

  data_audit      Is the data real, complete and correctly dated?
  alignment       Could a news item have been known before the prediction?
  labels          Is the target economically meaningful (excess return)?
  features_price  Are price features computed only from past information?
  walkforward     Is the test set strictly in the future of the training set?
  baselines       Does the model beat simple, hard-to-beat benchmarks?
  metrics         Are the metrics appropriate for imbalanced, noisy targets?
  stats_tests     Is any improvement statistically significant?
  backtest        Is the signal economically useful after costs?
  leakage         Do placebo and canary tests behave as expected?
  study           Orchestrates the full study and writes a validity report.
"""
