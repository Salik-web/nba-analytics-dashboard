from datetime import datetime
import pandas as pd
import streamlit as st
from dashboard.charts import (
    probability_bar,
    feature_importance_chart,
    standings_chart,
    recent_form_chart,
)


def render_header(last_refresh: datetime):
    st.title("🏀 NBA Game Outcome Predictor")
    st.caption(
        f"Live predictions powered by XGBoost + LightGBM ensemble | "
        f"Last refresh: **{last_refresh.strftime('%H:%M:%S')}**"
    )


def render_model_metrics(metrics: dict):
    if not metrics:
        return
    col1, col2, col3 = st.columns(3)
    xgb_auc = metrics.get("xgb_auc", 0)
    lgbm_auc = metrics.get("lgbm_auc", 0)
    ensemble_auc = (xgb_auc + lgbm_auc) / 2
    col1.metric("XGBoost CV AUC", f"{xgb_auc:.4f}")
    col2.metric("LightGBM CV AUC", f"{lgbm_auc:.4f}")
    col3.metric("Ensemble CV AUC", f"{ensemble_auc:.4f}")


def render_game_card(game_row: pd.Series):
    home = game_row["home_team"]
    away = game_row["away_team"]
    status = game_row.get("status", "")
    home_score = int(game_row.get("home_score", 0))
    away_score = int(game_row.get("away_score", 0))
    home_prob = game_row.get("home_win_prob", 0.5)

    with st.container():
        st.markdown("---")
        header_col, score_col, status_col = st.columns([4, 2, 2])

        with header_col:
            st.markdown(f"**{away}** @ **{home}**")

        with score_col:
            if home_score or away_score:
                st.markdown(f"**{away_score} – {home_score}**")
            else:
                st.markdown("*Upcoming*")

        with status_col:
            if status == "Final":
                st.success("Final")
            elif status in ("", None):
                st.info("Scheduled")
            else:
                st.warning(status)  # live period info

        st.plotly_chart(
            probability_bar(home_prob, home, away),
            use_container_width=True,
            config={"displayModeBar": False},
        )

        detail_col1, detail_col2, detail_col3, detail_col4 = st.columns(4)
        detail_col1.metric("Home Win Prob", f"{home_prob:.1%}")
        detail_col2.metric("Away Win Prob", f"{1 - home_prob:.1%}")
        detail_col3.metric("XGB", f"{game_row.get('home_win_prob_xgb', home_prob):.1%}")
        detail_col4.metric("LGBM", f"{game_row.get('home_win_prob_lgbm', home_prob):.1%}")


def render_no_games():
    st.info(
        "No games found for today. This could mean:\n"
        "- The NBA is on a rest day\n"
        "- The season hasn't started yet\n"
        "- The API returned no data\n\n"
        "Check the standings tab for historical stats."
    )


def render_standings(season_games: list[dict], teams: dict):
    from features.team_stats import TeamStatsCalculator
    from datetime import date

    if not season_games:
        st.warning("No season data loaded yet.")
        return

    calc = TeamStatsCalculator(season_games)
    today = date.today()

    rows = []
    for team_id, team in teams.items():
        wr = calc.win_rate(team_id, today)
        form = calc.recent_form(team_id, today, window=10)
        margin = calc.avg_point_diff(team_id, today)
        rows.append({
            "team_name": team.get("full_name", team.get("name", str(team_id))),
            "win_rate": wr,
            "recent_form": form,
            "avg_margin": round(margin, 1),
        })

    df = pd.DataFrame(rows).sort_values("win_rate", ascending=False).reset_index(drop=True)
    df.index += 1

    col1, col2 = st.columns([3, 2])
    with col1:
        st.plotly_chart(standings_chart(df), use_container_width=True)
    with col2:
        st.dataframe(
            df[["team_name", "win_rate", "recent_form", "avg_margin"]]
            .rename(columns={
                "team_name": "Team",
                "win_rate": "Win %",
                "recent_form": "Last 10",
                "avg_margin": "Avg Margin",
            })
            .style.format({"Win %": "{:.1%}", "Last 10": "{:.1%}"}),
            use_container_width=True,
            height=440,
        )


def render_feature_importance(predictor):
    try:
        imp_df = predictor.get_feature_importance()
        st.plotly_chart(feature_importance_chart(imp_df), use_container_width=True)
        st.dataframe(
            imp_df.style.format({
                "xgb_importance": "{:.4f}",
                "lgbm_importance": "{:.4f}",
                "avg_importance": "{:.4f}",
            }),
            use_container_width=True,
        )
    except Exception as e:
        st.error(f"Could not load feature importance: {e}")
