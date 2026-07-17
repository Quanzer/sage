"""
ingestion/fetcher.py

Fetches NBA game logs via nba_api (LeagueGameLog endpoint).
Groups by player, caches to disk.

Why LeagueGameLog instead of PlayerGameLog:
    - Single call fetches all players at once (no per-player rate limiting)
    - Returns game-by-game data enabling queries like "how did LeBron play vs Boston?"
    - Season-level data still derivable by aggregating game logs per player

Data flow:
    nba_api LeagueGameLog --> group by player --> artifacts/cache/players.json
"""

import json
import os
import time
import yaml
from nba_api.stats.endpoints import LeagueGameLog


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def fetch_league_game_log(season: str) -> list[dict]:
    """
    Fetches all regular season game logs for every player via LeagueGameLog.
    This is one API call vs hundreds of individual PlayerGameLog calls.

    Args:
        season: e.g. "2024-25"

    Returns:
        List of raw game log dicts (one per player-game)
    """
    print(f"Fetching LeagueGameLog for season {season}...")
    time.sleep(0.6)

    log = LeagueGameLog(
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="P",  # P = player-level stats
        timeout=60
    )

    df = log.get_data_frames()[0]
    print(f"Retrieved {len(df)} player-game rows.")
    return df.to_dict(orient="records")

def group_by_player(game_rows: list[dict]) -> list[dict]:
    """
    Groups flat game log rows by player, computing season totals + keeping game history.

    Each output dict has:
        - player_id, player_name, team (most recent)
        - season_totals: aggregated stats across all games
        - game_logs: list of individual game dicts for per-game queries

    Args:
        game_rows: Raw rows from LeagueGameLog

    Returns:
        List of player dicts with season totals + game history
    """
    from collections import defaultdict

    player_games = defaultdict(list)

    for row in game_rows:
        pid = row.get("PLAYER_ID")
        if pid:
            player_games[pid].append(row)

    players = []
    for pid, games in player_games.items():
        # Sort games by date descending (most recent first)
        games_sorted = sorted(games, key=lambda g: g.get("GAME_DATE", ""), reverse=True)
        sample = games_sorted[0]

        # Compute season totals
        def total(key): return sum(g.get(key, 0) or 0 for g in games)
        def avg(key, n): return round(total(key) / n, 1) if n > 0 else 0

        n = len(games)
        fga = total("FGA") or 1
        fg3a = total("FG3A") or 1
        fta = total("FTA") or 1

        players.append({
            "player_id": pid,
            "player_name": sample.get("PLAYER_NAME", "Unknown"),
            "team": sample.get("TEAM_ABBREVIATION", "N/A"),
            "games_played": n,
            "season_totals": {
                "points": total("PTS"),
                "rebounds": total("REB"),
                "assists": total("AST"),
                "steals": total("STL"),
                "blocks": total("BLK"),
                "turnovers": total("TOV"),
                "fg_pct": round(total("FGM") / fga, 3),
                "fg3_pct": round(total("FG3M") / fg3a, 3),
                "ft_pct": round(total("FTM") / fta, 3),
                "ppg": avg("PTS", n),
                "rpg": avg("REB", n),
                "apg": avg("AST", n),
            },
            "game_logs": games_sorted[:20],  # keep last 20 games to limit doc size
        })

    print(f"Grouped into {len(players)} players.")
    return players


def fetch_all_players(config: dict) -> list[dict]:
    """
    Main entry point. Fetches, groups, and caches all player data.
    """
    cache_path = config["data"]["cache_path"]

    if os.path.exists(cache_path):
        print(f"Cache found at {cache_path}. Loading from cache...")
        with open(cache_path, "r") as f:
            return json.load(f)

    season = config["data"]["seasons"][0]
    rows = fetch_league_game_log(season)
    players = group_by_player(rows)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(players, f, indent=2)

    print(f"Cached {len(players)} players to {cache_path}")
    return players


if __name__ == "__main__":
    config = load_config()
    players = fetch_all_players(config)

    print("\n--- Sample player ---")
    if players:
        s = players[0]
        print(f"Player: {s['player_name']} ({s['team']})")
        print(f"Games: {s['games_played']}")
        print(f"Season totals: {json.dumps(s['season_totals'], indent=2)}")
        print(f"Last game: {json.dumps(s['game_logs'][0], indent=2)}")
