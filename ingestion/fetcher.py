"""
ingestion/fetcher.py

Fetches NBA player stats from api.server.nbaapi.com — no auth required.
Pulls both per-game totals and advanced stats, then merges and caches them.

Data flow:
    api.server.nbaapi.com --> fetcher.py --> artifacts/cache/players.json

Endpoints used:
    /api/playertotals    — points, rebounds, assists, shooting splits, etc.
    /api/playeradvancedstats — PER, TS%, win shares, VORP, usage%, etc.
"""

import json
import os
import time
import requests
import yaml


BASE_URL = "https://api.server.nbaapi.com/api"


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def fetch_paginated(endpoint: str, season: int, page_size: int = 100) -> list[dict]:
    """
    Fetches all pages from a paginated nbaapi.com endpoint for a given season.

    Args:
        endpoint: e.g. "playertotals" or "playeradvancedstats"
        season: Integer year e.g. 2025
        page_size: Records per page (max 100)

    Returns:
        Full list of records across all pages
    """
    all_records = []
    page = 1

    while True:
        url = f"{BASE_URL}/{endpoint}"
        params = {
            "season": season,
            "page": page,
            "pageSize": page_size,
            "isPlayoff": False,
        }

        try:
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            print(f"  Request error on page {page}: {e}")
            break

        records = data.get("data", [])
        all_records.extend(records)

        pagination = data.get("pagination", {})
        total_pages = pagination.get("pages", 1)

        print(f"  Fetched page {page}/{total_pages} ({len(records)} records)")

        if page >= total_pages:
            break

        page += 1
        time.sleep(0.3)  # polite delay between pages

    return all_records


def merge_player_data(totals: list[dict], advanced: list[dict]) -> list[dict]:
    """
    Merges per-game totals with advanced stats by playerId.
    Advanced stats add PER, TS%, win shares, VORP, usage% to each player.

    Args:
        totals: List of player total stat dicts
        advanced: List of player advanced stat dicts

    Returns:
        Merged list with both stat sets per player
    """
    # Build lookup dict for advanced stats
    advanced_lookup = {p["playerId"]: p for p in advanced}

    merged = []
    for player in totals:
        pid = player["playerId"]
        adv = advanced_lookup.get(pid, {})

        merged_player = {**player}

        # Pull in key advanced metrics if available
        for key in ["per", "tsPercent", "usagePercent", "winShares", "vorp",
                    "assistPercent", "blockPercent", "stealPercent",
                    "offensiveBox", "defensiveBox", "box"]:
            if key in adv:
                merged_player[key] = adv[key]

        merged.append(merged_player)

    return merged


def fetch_all_players(config: dict) -> list[dict]:
    """
    Main entry point. Fetches and caches all player stats for configured season.

    Args:
        config: Loaded config.yaml dict

    Returns:
        List of merged player stat dicts
    """
    cache_path = config["data"]["cache_path"]

    # Load from cache if available
    if os.path.exists(cache_path):
        print(f"Cache found at {cache_path}. Loading from cache...")
        with open(cache_path, "r") as f:
            return json.load(f)

    # Parse season — config stores "2024-25", API wants integer 2025
    season_str = config["data"]["seasons"][0]
    season_year = int(season_str.split("-")[0]) + 1  # "2024-25" → 2025

    print(f"Fetching player totals for season {season_year}...")
    totals = fetch_paginated("playertotals", season=season_year)
    print(f"Total players (totals): {len(totals)}")

    print(f"\nFetching advanced stats for season {season_year}...")
    advanced = fetch_paginated("playeradvancedstats", season=season_year)
    print(f"Total players (advanced): {len(advanced)}")

    print("\nMerging totals + advanced stats...")
    merged = merge_player_data(totals, advanced)
    print(f"Merged player records: {len(merged)}")

    # Cache to disk
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"\nCached {len(merged)} players to {cache_path}")
    return merged


if __name__ == "__main__":
    config = load_config()
    players = fetch_all_players(config)

    print("\n--- Sample output ---")
    if players:
        sample = players[0]
        print(f"Player: {sample.get('playerName')}")
        print(json.dumps(sample, indent=2))
    else:
        print("No data returned.")
