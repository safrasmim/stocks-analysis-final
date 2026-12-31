"""
Production layer: turns the validated research design into a daily, monitored
signal service.

  data_quality   blocks scoring when prices are stale, gapped or implausible
  registry       versioned model artifacts with data hash, config and validation evidence
  signals        today's probabilities, gated by the out-of-sample evidence
  ledger         append-only record of every published signal, scored when outcomes arrive
  monitor        feature drift (PSI) and live track record
"""
