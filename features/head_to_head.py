from datetime import date, datetime


class HeadToHeadCalculator:
    def __init__(self, season_games: list[dict]):
        self._games = [g for g in season_games if g.get("status") == "Final"]

    @staticmethod
    def _parse_date(game: dict) -> date:
        raw = game.get("date", "")[:10]
        return datetime.strptime(raw, "%Y-%m-%d").date()

    def _matchups(self, team_a: int, team_b: int, as_of: date) -> list[dict]:
        result = []
        for g in self._games:
            home_id = g["home_team"]["id"]
            away_id = g["visitor_team"]["id"]
            if {home_id, away_id} == {team_a, team_b}:
                if self._parse_date(g) < as_of:
                    result.append(g)
        return result

    def h2h_record(self, team_a: int, team_b: int, as_of: date) -> tuple[int, int]:
        """Returns (wins_for_team_a, losses_for_team_a)."""
        games = self._matchups(team_a, team_b, as_of)
        wins = 0
        for g in games:
            home_id = g["home_team"]["id"]
            home_score = g.get("home_team_score", 0) or 0
            away_score = g.get("visitor_team_score", 0) or 0
            a_is_home = team_a == home_id
            a_won = (home_score > away_score) if a_is_home else (away_score > home_score)
            if a_won:
                wins += 1
        losses = len(games) - wins
        return wins, losses

    def h2h_win_rate(self, team_a: int, team_b: int, as_of: date) -> float:
        wins, losses = self.h2h_record(team_a, team_b, as_of)
        total = wins + losses
        return wins / total if total > 0 else 0.5

    def h2h_avg_margin(self, team_a: int, team_b: int, as_of: date) -> float:
        """Average point differential for team_a in head-to-head matchups."""
        games = self._matchups(team_a, team_b, as_of)
        if not games:
            return 0.0
        margins = []
        for g in games:
            home_id = g["home_team"]["id"]
            home_score = g.get("home_team_score", 0) or 0
            away_score = g.get("visitor_team_score", 0) or 0
            diff = home_score - away_score
            margins.append(diff if team_a == home_id else -diff)
        return sum(margins) / len(margins)
