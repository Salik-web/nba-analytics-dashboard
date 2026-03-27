from datetime import date, datetime
from collections import defaultdict


class TeamStatsCalculator:
    def __init__(self, season_games: list[dict]):
        # Pre-index games by team for O(1) lookups
        self._home_games: dict[int, list[dict]] = defaultdict(list)
        self._away_games: dict[int, list[dict]] = defaultdict(list)

        for g in season_games:
            if g.get("status") != "Final":
                continue
            home_id = g["home_team"]["id"]
            away_id = g["visitor_team"]["id"]
            self._home_games[home_id].append(g)
            self._away_games[away_id].append(g)

    @staticmethod
    def _parse_date(game: dict) -> date:
        raw = game.get("date", "")[:10]
        return datetime.strptime(raw, "%Y-%m-%d").date()

    def _all_games_before(self, team_id: int, as_of: date) -> list[dict]:
        games = self._home_games[team_id] + self._away_games[team_id]
        return [g for g in games if self._parse_date(g) < as_of]

    def _home_games_before(self, team_id: int, as_of: date) -> list[dict]:
        return [g for g in self._home_games[team_id] if self._parse_date(g) < as_of]

    def _away_games_before(self, team_id: int, as_of: date) -> list[dict]:
        return [g for g in self._away_games[team_id] if self._parse_date(g) < as_of]

    @staticmethod
    def _won(game: dict, team_id: int) -> bool:
        home_id = game["home_team"]["id"]
        home_score = game.get("home_team_score", 0) or 0
        away_score = game.get("visitor_team_score", 0) or 0
        if team_id == home_id:
            return home_score > away_score
        return away_score > home_score

    @staticmethod
    def _point_diff(game: dict, team_id: int) -> float:
        home_id = game["home_team"]["id"]
        home_score = game.get("home_team_score", 0) or 0
        away_score = game.get("visitor_team_score", 0) or 0
        diff = home_score - away_score
        return diff if team_id == home_id else -diff

    def win_rate(self, team_id: int, as_of: date, last_n: int = None) -> float:
        games = self._all_games_before(team_id, as_of)
        games.sort(key=self._parse_date)
        if last_n:
            games = games[-last_n:]
        if not games:
            return 0.5
        return sum(self._won(g, team_id) for g in games) / len(games)

    def recent_form(self, team_id: int, as_of: date, window: int = 10) -> float:
        return self.win_rate(team_id, as_of, last_n=window)

    def home_win_rate(self, team_id: int, as_of: date) -> float:
        games = self._home_games_before(team_id, as_of)
        if not games:
            return 0.5
        return sum(self._won(g, team_id) for g in games) / len(games)

    def away_win_rate(self, team_id: int, as_of: date) -> float:
        games = self._away_games_before(team_id, as_of)
        if not games:
            return 0.5
        return sum(self._won(g, team_id) for g in games) / len(games)

    def avg_point_diff(self, team_id: int, as_of: date, last_n: int = 10) -> float:
        games = self._all_games_before(team_id, as_of)
        games.sort(key=self._parse_date)
        games = games[-last_n:]
        if not games:
            return 0.0
        return sum(self._point_diff(g, team_id) for g in games) / len(games)
