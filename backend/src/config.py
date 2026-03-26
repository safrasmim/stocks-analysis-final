from __future__ import annotations

from pathlib import Path
from typing import Dict, List
from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SCRIPTS_DIR = BASE_DIR / "scripts"
LOGS_DIR = BASE_DIR / "logs"

for _path in [DATA_DIR, MODELS_DIR, SCRIPTS_DIR, LOGS_DIR]:
    _path.mkdir(parents=True, exist_ok=True)

class Settings(BaseSettings):
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True
    log_level: str = "INFO"
    frontend_origin: str = "http://localhost:3000"
    max_live_lookback_days: int = 7
    live_news_fresh_hours: int = 24
    fallback_news_lookback_days: int = 7
    hold_band_low: float = 0.42
    hold_band_high: float = 0.58

    class Config:
        env_file = BASE_DIR / ".env"
        env_file_encoding = "utf-8"

settings = Settings()

API_TITLE = "Tadawul Hybrid Signal API"
API_VERSION = "3.0.0"
API_DESCRIPTION = (
    "Macro-aware Saudi equity signal engine combining announcements, market news, "
    "OHLC context and fallback logic."
)

CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    settings.frontend_origin,
]

# Sector-balanced starter basket for thesis demonstration.
TICKERS: Dict[str, Dict[str, str]] = {
    "1120": {"name": "Al Rajhi Bank", "sector": "Banking", "description": "Large-cap Islamic bank sensitive to rates and domestic credit."},
    "2010": {"name": "SABIC", "sector": "Materials", "description": "Global petrochemicals player tied to commodity and demand cycles."},
    "2222": {"name": "Saudi Aramco", "sector": "Energy", "description": "Energy major linked to oil-price and geopolitical shocks."},
    "4004": {"name": "Dallah Healthcare", "sector": "Healthcare", "description": "Defensive healthcare exposure for sector diversification."},
    "4003": {"name": "eXtra", "sector": "Consumer Discretionary", "description": "Retail and electronics proxy for consumer demand."},
    "4110": {"name": "TAWUNIYA", "sector": "Insurance", "description": "Insurance and defensive financial exposure."},
    "7010": {"name": "STC", "sector": "Telecommunications", "description": "Telecom and digital infrastructure exposure."},
    "7203": {"name": "Elm", "sector": "Software & Services", "description": "Software and digital services exposure."},
}

# Fallback aliases for current repo coverage.
TICKER_ALIASES: Dict[str, str] = {
    "1150": "1120",
    "1211": "2010",
    "4325": "4110",
}

TICKER_NAMES: Dict[str, str] = {k: v["name"] for k, v in TICKERS.items()}

DATA_FILES = {
    "ohlc": DATA_DIR / "stock_prices.csv",
    "macro": DATA_DIR / "macro_indicators.csv",
    "sample_news": DATA_DIR / "raw_news_sample.csv",
    "ingested_news_csv": DATA_DIR / "tdwl_news_announcements.csv",
    "ingested_news_parquet": DATA_DIR / "tdwl_news_announcements.parquet",
}

EVENT_IMPORTANCE = {
    "earnings": 1.35,
    "dividend": 1.25,
    "contract": 1.20,
    "guidance": 1.20,
    "management": 1.00,
    "regulatory": 1.10,
    "macro": 1.25,
    "commodity": 1.20,
    "geopolitical": 1.30,
    "general": 0.90,
}

SECTOR_MACRO_SENSITIVITY = {
    "Banking": {"rates": 1.20, "oil": 0.60, "risk": 1.00, "gold": 0.20},
    "Materials": {"rates": 0.50, "oil": 1.10, "risk": 1.10, "gold": 0.20},
    "Energy": {"rates": 0.30, "oil": 1.40, "risk": 1.30, "gold": 0.10},
    "Healthcare": {"rates": 0.30, "oil": 0.10, "risk": 0.50, "gold": 0.10},
    "Consumer Discretionary": {"rates": 0.90, "oil": 0.30, "risk": 0.90, "gold": 0.10},
    "Insurance": {"rates": 0.70, "oil": 0.20, "risk": 0.70, "gold": 0.10},
    "Telecommunications": {"rates": 0.40, "oil": 0.20, "risk": 0.60, "gold": 0.10},
    "Software & Services": {"rates": 0.50, "oil": 0.10, "risk": 0.70, "gold": 0.10},
}

SUPPORTED_MODELS: List[str] = [
    "ensemble",
    "random_forest",
    "xgboost",
    "lstm",
    "rnn",
    "hybrid",
]
