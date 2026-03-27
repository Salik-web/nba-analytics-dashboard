from datetime import date, datetime
import pandas as pd
from features.team_stats import TeamStatsCalculator
from features.head_to_head import HeadToHeadCalculator
from config import FEATURE_COLUMNS, TARGET_COLUMN


class FeaturePipeline:
    def __init__(self, season_games: list[dict]):
        self.stats = TeamStatsCalculator(season_games)
        self.h2h = HeadToHeadCalculator(season_games)

    @staticmethod
    def _parse_date(game: dict) -> date:
        raw = game.get("date", "")[:10]
        return datetime.strptime(raw, "%Y-%m-%d").date()

    def build_game_features(self, game: dict, as_of: date) -> dict:
        home_id = game["home_team"]["id"]
        away_id = game["visitor_team"]["id"]

        hw = self.stats.win_rate(home_id, as_of)
        aw = self.stats.win_rate(away_id, as_of)
        hrf = self.stats.recent_form(home_id, as_of)
        arf = self.stats.recent_form(away_id, as_of)

        features = {
            "home_win_rate": hw,
            "away_win_rate": aw,
            "home_recent_form": hrf,
            "away_recent_form": arf,
            "home_home_win_rate": self.stats.home_win_rate(home_id, as_of),
            "away_away_win_rate": self.stats.away_win_rate(away_id, as_of),
            "home_avg_margin": self.stats.avg_point_diff(home_id, as_of),
            "away_avg_margin": self.stats.avg_point_diff(away_id, as_of),
            "h2h_home_win_rate": self.h2h.h2h_win_rate(home_id, away_id, as_of),
            "h2h_avg_margin": self.h2h.h2h_avg_margin(home_id, away_id, as_of),
            "win_rate_diff": hw - aw,
            "form_diff": hrf - arf,
        }
        return features

    def build_training_dataset(self, season_games: list[dict]) -> pd.DataFrame:
        """Build feature matrix + target for all completed games (no data leakage)."""
        rows = []
        for game in season_games:
            if game.get("status") != "Final":
                continue
            home_score = game.get("home_team_score") or 0
            away_score = game.get("visitor_team_score") or 0
            if home_score == 0 and away_score == 0:
                continue

            game_date = self._parse_date(game)
            features = self.build_game_features(game, as_of=game_date)
            features[TARGET_COLUMN] = 1 if home_score > away_score else 0
            features["game_id"] = game["id"]
            rows.append(features)

        df = pd.DataFrame(rows)
        return df.dropna(subset=FEATURE_COLUMNS)

    def build_prediction_features(self, todays_games: list[dict]) -> pd.DataFrame:
        """Build features for upcoming/live games using today's date."""
        today = date.today()
        rows = []
        for game in todays_games:
            features = self.build_game_features(game, as_of=today)
            features["game_id"] = game["id"]
            features["home_team"] = game["home_team"]["full_name"]
            features["away_team"] = game["visitor_team"]["full_name"]
            features["status"] = game.get("status", "")
            features["home_score"] = game.get("home_team_score") or 0
            features["away_score"] = game.get("visitor_team_score") or 0
            rows.append(features)

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
