import os
from dotenv import load_dotenv

load_dotenv()

# API
API_BASE_URL = "https://api.balldontlie.io/v1"
API_KEY = os.getenv("BALLDONTLIE_API_KEY", "")
API_RATE_LIMIT_SLEEP = 12  # seconds between requests (5 req/min free tier)
API_MAX_RETRIES = 3
API_RETRY_DELAYS = [30, 60, 120]  # exponential backoff on 429

# Cache
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
CACHE_TEAMS_TTL = 86400       # 24 hours
CACHE_GAMES_TTL = 300         # 5 minutes
CACHE_SEASON_TTL = 3600       # 1 hour for historical season data

# Model
CURRENT_SEASON = 2024
TRAINING_SEASONS = [2022, 2023, 2024]
MODEL_ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "models", "artifacts")

FEATURE_COLUMNS = [
    "home_win_rate",
    "away_win_rate",
    "home_recent_form",
    "away_recent_form",
    "home_home_win_rate",
    "away_away_win_rate",
    "home_avg_margin",
    "away_avg_margin",
    "h2h_home_win_rate",
    "h2h_avg_margin",
    "win_rate_diff",
    "form_diff",
]

TARGET_COLUMN = "home_team_won"

# XGBoost hyperparameters
XGB_PARAMS = {
    "objective": "binary:logistic",
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "auc",
    "random_state": 42,
    "use_label_encoder": False,
}

# LightGBM hyperparameters
LGBM_PARAMS = {
    "objective": "binary",
    "n_estimators": 200,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "random_state": 42,
    "verbose": -1,
}

# Dashboard
DASHBOARD_REFRESH_INTERVAL_MS = 300_000  # 5 minutes in milliseconds
