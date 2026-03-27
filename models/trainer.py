"""
Run standalone to train models:
    python -m models.trainer
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

from config import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TRAINING_SEASONS,
    MODEL_ARTIFACTS_DIR,
    XGB_PARAMS,
    LGBM_PARAMS,
)


def train(df: pd.DataFrame = None):
    if df is None:
        from data.data_loader import DataLoader
        from features.feature_pipeline import FeaturePipeline

        print("Loading training data...")
        loader = DataLoader()
        games = loader.get_multi_season_games(TRAINING_SEASONS)
        pipeline = FeaturePipeline(games)
        df = pipeline.build_training_dataset(games)

    print(f"Training on {len(df)} games...")
    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # XGBoost
    xgb_model = xgb.XGBClassifier(**XGB_PARAMS)
    xgb_scores = cross_val_score(xgb_model, X_scaled, y, cv=5, scoring="roc_auc")
    xgb_model.fit(X_scaled, y)
    print(f"XGBoost CV AUC: {xgb_scores.mean():.4f} ± {xgb_scores.std():.4f}")

    # LightGBM
    lgb_model = lgb.LGBMClassifier(**LGBM_PARAMS)
    lgb_scores = cross_val_score(lgb_model, X_scaled, y, cv=5, scoring="roc_auc")
    lgb_model.fit(X_scaled, y)
    print(f"LightGBM CV AUC: {lgb_scores.mean():.4f} ± {lgb_scores.std():.4f}")

    # Save artifacts
    os.makedirs(MODEL_ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(xgb_model, os.path.join(MODEL_ARTIFACTS_DIR, "xgb_model.pkl"))
    joblib.dump(lgb_model, os.path.join(MODEL_ARTIFACTS_DIR, "lgbm_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_ARTIFACTS_DIR, "scaler.pkl"))
    joblib.dump(
        {"xgb_auc": float(xgb_scores.mean()), "lgbm_auc": float(lgb_scores.mean())},
        os.path.join(MODEL_ARTIFACTS_DIR, "metrics.pkl"),
    )
    print("Models saved.")
    return xgb_model, lgb_model, scaler


if __name__ == "__main__":
    train()
