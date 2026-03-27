from datetime import date
from data.api_client import BallDontLieClient
from data.cache_manager import CacheManager
from config import CACHE_TEAMS_TTL, CACHE_GAMES_TTL, CACHE_SEASON_TTL


class DataLoader:
    def __init__(self):
        self.client = BallDontLieClient()
        self.cache = CacheManager()

    def get_all_teams(self) -> dict[int, dict]:
        """Returns {team_id: team_dict}. Cached for 24h."""
        key = "teams"
        if self.cache.is_stale(key, CACHE_TEAMS_TTL):
            print("Fetching teams from API...")
            teams = self.client.get_teams()
            self.cache.write(key, teams)
        else:
            teams = self.cache.read(key)
        return {t["id"]: t for t in teams}

    def get_season_games(self, season: int) -> list[dict]:
        """Returns all completed games for a season. Cached for 1h."""
        key = f"games_season_{season}"
        if self.cache.is_stale(key, CACHE_SEASON_TTL):
            print(f"Fetching season {season} games from API...")
            games = self.client.get_games(season=season)
            # Only cache completed games
            completed = [g for g in games if g.get("status") == "Final"]
            self.cache.write(key, completed)
        else:
            completed = self.cache.read(key) or []
        return completed

    def get_todays_games(self) -> list[dict]:
        """Returns today's games (live + scheduled). Cached for 5 min."""
        today = date.today().strftime("%Y-%m-%d")
        key = f"games_today_{today}"
        if self.cache.is_stale(key, CACHE_GAMES_TTL):
            print(f"Fetching today's ({today}) games from API...")
            games = self.client.get_todays_games(today)
            self.cache.write(key, games)
        else:
            games = self.cache.read(key) or []
        return games

    def get_multi_season_games(self, seasons: list[int]) -> list[dict]:
        """Aggregate completed games across multiple seasons."""
        all_games = []
        for season in seasons:
            all_games.extend(self.get_season_games(season))
        return all_games
