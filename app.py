import streamlit as st
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

from config import CURRENT_SEASON, TRAINING_SEASONS, DASHBOARD_REFRESH_INTERVAL_MS
from data.data_loader import DataLoader
from features.feature_pipeline import FeaturePipeline
from models.predictor import Predictor
from dashboard.refresh_scheduler import start_background_refresh
from dashboard import components

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NBA Analytics Dashboard",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Auto-refresh every 5 minutes ───────────────────────────────────────────────
st_autorefresh(interval=DASHBOARD_REFRESH_INTERVAL_MS, key="autorefresh")

# ── Cached resource initialisation (runs once per session) ────────────────────
@st.cache_resource(show_spinner=False)
def get_loader():
    return DataLoader()


@st.cache_resource(show_spinner=False)
def get_predictor():
    return Predictor()


@st.cache_data(ttl=3600, show_spinner=False)
def load_season_games(seasons):
    loader = get_loader()
    return loader.get_multi_season_games(list(seasons))


@st.cache_data(ttl=300, show_spinner=False)
def load_teams():
    return get_loader().get_all_teams()


# ── Bootstrap background refresh ──────────────────────────────────────────────
loader = get_loader()
predictor = get_predictor()
start_background_refresh(loader, interval_seconds=300)

last_refresh = st.session_state.get("last_refresh", datetime.now())

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Controls")

    if st.button("Force Refresh Data"):
        loader.cache.invalidate(f"games_today_{datetime.now().strftime('%Y-%m-%d')}")
        st.cache_data.clear()
        st.session_state["last_refresh"] = datetime.now()
        st.rerun()

    st.divider()

    if not predictor.models_exist():
        st.warning("Models not trained yet.")
        if st.button("Train Models Now", type="primary"):
            with st.spinner("Training XGBoost + LightGBM... (this may take several minutes due to API rate limits)"):
                try:
                    from models.trainer import train as train_models
                    games = load_season_games(tuple(TRAINING_SEASONS))
                    pipeline = FeaturePipeline(games)
                    df = pipeline.build_training_dataset(games)
                    if len(df) < 50:
                        st.error(f"Only {len(df)} training samples found. Need at least 50. Check your API key and season data.")
                    else:
                        train_models(df)
                        st.success("Training complete!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {e}")
    else:
        metrics = predictor.get_metrics()
        if metrics:
            st.subheader("Model Performance")
            st.metric("XGBoost CV AUC", f"{metrics.get('xgb_auc', 0):.4f}")
            st.metric("LightGBM CV AUC", f"{metrics.get('lgbm_auc', 0):.4f}")

    st.divider()
    st.caption(f"Season: {CURRENT_SEASON} | Training: {TRAINING_SEASONS}")

# ── Main content ──────────────────────────────────────────────────────────────
components.render_header(last_refresh)

tab_today, tab_standings, tab_model = st.tabs(
    ["Today's Games", "Standings", "Model Insights"]
)

# ── Tab 1: Today's Games ──────────────────────────────────────────────────────
with tab_today:
    with st.spinner("Loading today's games..."):
        try:
            todays_games = loader.get_todays_games()
        except Exception as e:
            st.error(f"Failed to fetch today's games: {e}")
            todays_games = []

    if not todays_games:
        components.render_no_games()
    elif not predictor.models_exist():
        st.warning(
            "Models not trained yet. Train them from the sidebar to see predictions. "
            "Showing game info without predictions."
        )
        for game in todays_games:
            home = game["home_team"]["full_name"]
            away = game["visitor_team"]["full_name"]
            status = game.get("status", "")
            home_score = game.get("home_team_score") or 0
            away_score = game.get("visitor_team_score") or 0
            st.markdown(f"**{away} @ {home}** | {away_score}–{home_score} | {status}")
    else:
        with st.spinner("Building predictions..."):
            try:
                season_games = load_season_games(tuple(TRAINING_SEASONS))
                pipeline = FeaturePipeline(season_games)
                features_df = pipeline.build_prediction_features(todays_games)
                if features_df.empty:
                    components.render_no_games()
                else:
                    predictions_df = predictor.predict_proba(features_df)
                    st.subheader(f"{len(predictions_df)} game(s) today")
                    for _, row in predictions_df.iterrows():
                        components.render_game_card(row)
            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.exception(e)

# ── Tab 2: Standings ──────────────────────────────────────────────────────────
with tab_standings:
    with st.spinner("Loading standings..."):
        try:
            teams = load_teams()
            season_games = load_season_games(tuple([CURRENT_SEASON]))
            components.render_standings(season_games, teams)
        except Exception as e:
            st.error(f"Failed to load standings: {e}")

# ── Tab 3: Model Insights ─────────────────────────────────────────────────────
with tab_model:
    if not predictor.models_exist():
        st.info("Train the models from the sidebar to see feature importance and metrics.")
    else:
        st.subheader("Model Metrics")
        components.render_model_metrics(predictor.get_metrics())

        st.subheader("Feature Importance")
        components.render_feature_importance(predictor)

        with st.expander("Feature Descriptions"):
            st.markdown("""
| Feature | Description |
|---|---|
| `home_win_rate` | Season win rate for home team |
| `away_win_rate` | Season win rate for away team |
| `home_recent_form` | Last 10-game win rate, home team |
| `away_recent_form` | Last 10-game win rate, away team |
| `home_home_win_rate` | Home team's record specifically at home |
| `away_away_win_rate` | Away team's record specifically on the road |
| `home_avg_margin` | Avg point diff last 10 games, home team |
| `away_avg_margin` | Avg point diff last 10 games, away team |
| `h2h_home_win_rate` | Head-to-head win rate (home team perspective) |
| `h2h_avg_margin` | H2H average margin (home team perspective) |
| `win_rate_diff` | `home_win_rate − away_win_rate` |
| `form_diff` | `home_recent_form − away_recent_form` |
""")
