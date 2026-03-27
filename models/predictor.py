import os
import joblib
import numpy as np
import pandas as pd
from config import FEATURE_COLUMNS, MODEL_ARTIFACTS_DIR


class Predictor:
    def __init__(self):
        self._xgb = None
        self._lgbm = None
        self._scaler = None
        self._metrics = None

    def _load(self):
        if self._xgb is not None:
            return
        xgb_path = os.path.join(MODEL_ARTIFACTS_DIR, "xgb_model.pkl")
        lgbm_path = os.path.join(MODEL_ARTIFACTS_DIR, "lgbm_model.pkl")
        scaler_path = os.path.join(MODEL_ARTIFACTS_DIR, "scaler.pkl")
        metrics_path = os.path.join(MODEL_ARTIFACTS_DIR, "metrics.pkl")

        if not os.path.exists(xgb_path):
            raise FileNotFoundError(
                "Models not trained yet. Run: python -m models.trainer"
            )
        self._xgb = joblib.load(xgb_path)
        self._lgbm = joblib.load(lgbm_path)
        self._scaler = joblib.load(scaler_path)
        if os.path.exists(metrics_path):
            self._metrics = joblib.load(metrics_path)

    def models_exist(self) -> bool:
        return os.path.exists(os.path.join(MODEL_ARTIFACTS_DIR, "xgb_model.pkl"))

    def predict_proba(self, features_df: pd.DataFrame) -> pd.DataFrame:
        self._load()
        X = features_df[FEATURE_COLUMNS].fillna(0.5).values
        X_scaled = self._scaler.transform(X)

        xgb_proba = self._xgb.predict_proba(X_scaled)[:, 1]
        lgbm_proba = self._lgbm.predict_proba(X_scaled)[:, 1]
        ensemble = (xgb_proba + lgbm_proba) / 2

        result = features_df.copy()
        result["home_win_prob_xgb"] = xgb_proba
        result["home_win_prob_lgbm"] = lgbm_proba
        result["home_win_prob"] = ensemble
        result["away_win_prob"] = 1 - ensemble
        return result

    def get_feature_importance(self) -> pd.DataFrame:
        self._load()
        xgb_imp = self._xgb.feature_importances_
        lgbm_imp = self._lgbm.feature_importances_
        # Normalize
        xgb_imp = xgb_imp / xgb_imp.sum()
        lgbm_imp = lgbm_imp / lgbm_imp.sum()
        return pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "xgb_importance": xgb_imp,
            "lgbm_importance": lgbm_imp,
            "avg_importance": (xgb_imp + lgbm_imp) / 2,
        }).sort_values("avg_importance", ascending=False)

    def get_metrics(self) -> dict:
        self._load()
        return self._metrics or {}
