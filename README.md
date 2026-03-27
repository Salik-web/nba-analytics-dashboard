# NBA Real-Time Analytics Dashboard

A machine learning system that ingests live NBA game data, predicts game outcomes using an XGBoost + LightGBM ensemble, and displays results in an interactive Streamlit dashboard with auto-refresh.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1+-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-4.4+-green)

---

## Features

- **Live Data Pipeline** — fetches today's games and scores from the BallDontLie API with rate-limit-aware retries and a 5-minute cache
- **Feature Engineering** — 12 features including team win rates, recent form (last 10 games), home/away splits, and head-to-head records — all computed without data leakage
- **ML Ensemble** — XGBoost + LightGBM trained on 3 seasons of historical games, evaluated with 5-fold cross-validation (AUC ~0.65)
- **Interactive Dashboard** — win probability bars, team standings, and feature importance charts powered by Plotly
- **Auto-Refresh** — background cache-warming thread + 5-minute page refresh keep predictions up to date

---

## Project Structure

```
├── app.py                        # Streamlit dashboard entry point
├── config.py                     # API settings, hyperparameters, constants
├── requirements.txt
├── .env.example                  # Copy to .env and add your API key
│
├── data/
│   ├── api_client.py             # BallDontLie API client (rate-limit aware)
│   ├── cache_manager.py          # Thread-safe JSON file cache
│   └── data_loader.py            # Cache-aside pattern over API client
│
├── features/
│   ├── team_stats.py             # Win rates, recent form, home/away splits
│   ├── head_to_head.py           # H2H records and point margins
│   └── feature_pipeline.py       # Assembles feature vectors (no data leakage)
│
├── models/
│   ├── trainer.py                # Model training with 5-fold CV
│   ├── predictor.py              # Loads artifacts, runs ensemble inference
│   └── artifacts/                # Saved models (generated after training)
│
└── dashboard/
    ├── charts.py                 # Plotly figure factories
    ├── components.py             # Streamlit rendering functions
    └── refresh_scheduler.py      # Background cache-warming thread
```

---

## Quickstart

### 1. Get a Free API Key

Sign up at [balldontlie.io](https://www.balldontlie.io) — the free tier allows 5 requests/minute.

### 2. Clone and Set Up

```bash
git clone https://github.com/YOUR_USERNAME/nba-analytics-dashboard.git
cd nba-analytics-dashboard

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

### 3. Configure API Key

```bash
copy .env.example .env
```

Edit `.env`:
```
BALLDONTLIE_API_KEY=your_key_here
```

### 4. Run the Dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 5. Train the Models

Click **"Train Models Now"** in the sidebar. This fetches 3 seasons of historical games (~8–12 minutes due to API rate limits) and trains both models.

---

## Features Used for Prediction

| Feature | Description |
|---|---|
| `home_win_rate` | Season win rate for home team |
| `away_win_rate` | Season win rate for away team |
| `home_recent_form` | Last 10-game win rate, home team |
| `away_recent_form` | Last 10-game win rate, away team |
| `home_home_win_rate` | Home team's record specifically at home |
| `away_away_win_rate` | Away team's record specifically on the road |
| `home_avg_margin` | Avg point differential last 10 games, home team |
| `away_avg_margin` | Avg point differential last 10 games, away team |
| `h2h_home_win_rate` | Head-to-head win rate (home team perspective) |
| `h2h_avg_margin` | H2H average margin (home team perspective) |
| `win_rate_diff` | `home_win_rate − away_win_rate` |
| `form_diff` | `home_recent_form − away_recent_form` |

---

## Model Performance

| Model | CV AUC |
|---|---|
| XGBoost | ~0.654 |
| LightGBM | ~0.638 |
| Ensemble | ~0.646 |

AUC of 0.65 is consistent with published NBA prediction benchmarks — professional sports are inherently difficult to predict due to randomness, injuries, and strategic variation.

---

## Stack

- **Data** — [BallDontLie API](https://www.balldontlie.io) (free tier)
- **ML** — XGBoost, LightGBM, scikit-learn
- **Dashboard** — Streamlit, Plotly
- **Caching** — JSON file cache with filelock for thread safety
- **Background refresh** — Python threading
