import plotly.graph_objects as go
import plotly.express as px
import pandas as pd


def win_probability_gauge(home_prob: float, home_name: str, away_name: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(home_prob * 100, 1),
        number={"suffix": "%", "font": {"size": 28}},
        title={"text": f"{home_name} Win Probability", "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": "#1f77b4"},
            "steps": [
                {"range": [0, 40], "color": "#ffcccc"},
                {"range": [40, 60], "color": "#fffacc"},
                {"range": [60, 100], "color": "#ccffcc"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": 50,
            },
        },
    ))
    fig.update_layout(height=220, margin=dict(t=50, b=10, l=20, r=20))
    return fig


def probability_bar(home_prob: float, home_name: str, away_name: str) -> go.Figure:
    away_prob = 1 - home_prob
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[home_prob * 100],
        y=[""],
        orientation="h",
        name=home_name,
        marker_color="#1f77b4",
        text=f"{home_name} {home_prob*100:.1f}%",
        textposition="inside",
    ))
    fig.add_trace(go.Bar(
        x=[away_prob * 100],
        y=[""],
        orientation="h",
        name=away_name,
        marker_color="#d62728",
        text=f"{away_name} {away_prob*100:.1f}%",
        textposition="inside",
    ))
    fig.update_layout(
        barmode="stack",
        height=70,
        showlegend=False,
        margin=dict(t=5, b=5, l=5, r=5),
        xaxis=dict(range=[0, 100], showticklabels=False),
        yaxis=dict(showticklabels=False),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def feature_importance_chart(importance_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=importance_df["xgb_importance"],
        y=importance_df["feature"],
        orientation="h",
        name="XGBoost",
        marker_color="#ff7f0e",
    ))
    fig.add_trace(go.Bar(
        x=importance_df["lgbm_importance"],
        y=importance_df["feature"],
        orientation="h",
        name="LightGBM",
        marker_color="#2ca02c",
    ))
    fig.update_layout(
        title="Feature Importance (Normalized)",
        barmode="group",
        height=400,
        margin=dict(t=40, b=20, l=180, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        xaxis_title="Importance",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def recent_form_chart(games_won: list[bool], team_name: str) -> go.Figure:
    labels = ["W" if w else "L" for w in games_won]
    colors = ["#2ca02c" if w else "#d62728" for w in games_won]
    y_vals = [1 if w else 0 for w in games_won]

    fig = go.Figure(go.Scatter(
        x=list(range(1, len(y_vals) + 1)),
        y=y_vals,
        mode="markers+lines",
        marker=dict(color=colors, size=12, symbol=["circle" if w else "x" for w in games_won]),
        line=dict(color="#888", width=1, dash="dot"),
        text=labels,
    ))
    fig.update_layout(
        title=f"{team_name} — Last {len(games_won)} Games",
        height=160,
        margin=dict(t=35, b=20, l=20, r=20),
        xaxis=dict(showticklabels=False, title="Recent →"),
        yaxis=dict(range=[-0.2, 1.2], showticklabels=False),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def standings_chart(standings_df: pd.DataFrame) -> go.Figure:
    top = standings_df.head(15)
    fig = px.bar(
        top,
        x="win_rate",
        y="team_name",
        orientation="h",
        color="win_rate",
        color_continuous_scale="RdYlGn",
        range_color=[0.3, 0.8],
        labels={"win_rate": "Win Rate", "team_name": ""},
        text=top["win_rate"].apply(lambda x: f"{x:.1%}"),
    )
    fig.update_layout(
        title="Team Win Rates (Current Season)",
        height=450,
        margin=dict(t=40, b=20, l=160, r=20),
        coloraxis_showscale=False,
        yaxis=dict(autorange="reversed"),
    )
    fig.update_traces(textposition="outside")
    return fig
