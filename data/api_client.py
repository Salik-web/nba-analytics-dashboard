import time
import requests
from config import API_BASE_URL, API_KEY, API_RATE_LIMIT_SLEEP, API_MAX_RETRIES, API_RETRY_DELAYS


class RateLimitError(Exception):
    pass


class BallDontLieClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"Authorization": API_KEY})
        self._last_request_time = 0.0

    def _get(self, endpoint: str, params: dict = None) -> dict:
        url = f"{API_BASE_URL}/{endpoint}"
        params = params or {}

        # Enforce rate limit
        elapsed = time.time() - self._last_request_time
        if elapsed < API_RATE_LIMIT_SLEEP:
            time.sleep(API_RATE_LIMIT_SLEEP - elapsed)

        for attempt in range(API_MAX_RETRIES):
            try:
                resp = self.session.get(url, params=params, timeout=30)
                self._last_request_time = time.time()

                if resp.status_code == 401:
                    raise PermissionError(
                        "API key is missing or invalid (401 Unauthorized).\n"
                        "1. Get a free key at https://www.balldontlie.io\n"
                        "2. Create a .env file in the project root:\n"
                        "   BALLDONTLIE_API_KEY=your_key_here"
                    )

                if resp.status_code == 429:
                    wait = API_RETRY_DELAYS[min(attempt, len(API_RETRY_DELAYS) - 1)]
                    print(f"Rate limited. Retrying in {wait}s (attempt {attempt + 1})...")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                return resp.json()

            except (PermissionError, RateLimitError):
                raise
            except requests.exceptions.RequestException as e:
                if attempt == API_MAX_RETRIES - 1:
                    raise
                print(f"Request failed: {e}. Retrying...")
                time.sleep(API_RETRY_DELAYS[attempt])

        raise RateLimitError(f"Max retries exceeded for {url}")

    def get_teams(self) -> list[dict]:
        data = self._get("teams", {"per_page": 100})
        return data.get("data", [])

    def get_games(
        self,
        season: int,
        start_date: str = None,
        end_date: str = None,
        team_ids: list[int] = None,
        per_page: int = 100,
    ) -> list[dict]:
        """Fetch all games for a season, handling cursor-based pagination."""
        params = {"seasons[]": season, "per_page": per_page}
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        if team_ids:
            params["team_ids[]"] = team_ids

        all_games = []
        cursor = None

        while True:
            if cursor:
                params["cursor"] = cursor

            response = self._get("games", params)
            games = response.get("data", [])
            all_games.extend(games)

            next_cursor = response.get("meta", {}).get("next_cursor")
            if not next_cursor:
                break
            cursor = next_cursor

        return all_games

    def get_todays_games(self, date_str: str) -> list[dict]:
        """Fetch games for a specific date (YYYY-MM-DD)."""
        response = self._get("games", {"dates[]": date_str, "per_page": 100})
        return response.get("data", [])
