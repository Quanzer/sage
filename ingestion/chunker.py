"""
ingestion/chunker.py

Converts player dicts (season totals + game logs) into text documents for RAG.
Each player gets one document with season summary + recent game-by-game breakdown.

This enables two query types:
    Season-level: "What were LeBron's stats this season?"
    Game-level:   "How did Curry play against Boston?"
"""

import json
import yaml
from typing import Optional


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def pct(value: Optional[float], decimals: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{round(value * 100, decimals)}%"


def player_to_document(player: dict) -> dict:
    """
    Converts a player dict into a natural language text document.
    Includes season totals + last N game logs for richer retrieval.
    """
    name = player.get("player_name", "Unknown")
    team = player.get("team", "N/A")
    games = player.get("games_played", 0)
    totals = player.get("season_totals", {})
    game_logs = player.get("game_logs", [])


    # Season summary section
    season_section = f"""Player: {name}
Team: {team} | Season: 2025-26
Games Played: {games}

SEASON AVERAGES
Points Per Game: {totals.get('ppg', 'N/A')} PPG ({totals.get('points', 'N/A')} total)
Rebounds Per Game: {totals.get('rpg', 'N/A')} RPG ({totals.get('rebounds', 'N/A')} total)
Assists Per Game: {totals.get('apg', 'N/A')} APG ({totals.get('assists', 'N/A')} total)
Steals: {totals.get('steals', 'N/A')} | Blocks: {totals.get('blocks', 'N/A')} | Turnovers: {totals.get('turnovers', 'N/A')}
FG%: {pct(totals.get('fg_pct'))} | 3PT%: {pct(totals.get('fg3_pct'))} | FT%: {pct(totals.get('ft_pct'))}"""

    # Recent games section
    game_lines = []
    for g in game_logs[:10]:  # last 10 games
        date = g.get("GAME_DATE", "N/A")
        matchup = g.get("MATCHUP", "N/A")
        wl = g.get("WL", "N/A")
        pts = g.get("PTS", 0)
        reb = g.get("REB", 0)
        ast = g.get("AST", 0)
        stl = g.get("STL", 0)
        blk = g.get("BLK", 0)
        fg_pct = g.get("FG_PCT", 0)
        fg3_pct = g.get("FG3_PCT", 0)
        min_played = g.get("MIN", "N/A")
        game_lines.append(
            f"  {date} | {matchup} ({wl}) | {pts}pts {reb}reb {ast}ast "
            f"{stl}stl {blk}blk | FG: {pct(fg_pct)} 3PT: {pct(fg3_pct)} | {min_played} min"
        )

    recent_section = "RECENT GAMES (last 10)\n" + "\n".join(game_lines) if game_lines else ""
    text = season_section + "\n\n" + recent_section

    return {
        "text": text.strip(),
        "metadata": {
            "player_id": str(player.get("player_id", "")),
            "player_name": name,
            "team": team,
            "games_played": games,
        }
    }


def chunk_players(players: list[dict], config: dict) -> list[dict]:
    """Converts all player dicts into text documents."""
    documents = [player_to_document(p) for p in players]
    print(f"Chunked {len(documents)} player documents.")
    return documents


if __name__ == "__main__":
    config = load_config()
    with open(config["data"]["cache_path"]) as f:
        players = json.load(f)

    documents = chunk_players(players, config)

    print("\n--- Sample document ---\n")
    print(documents[0]["text"])
    print(f"\nTotal: {len(documents)} docs")
    print(f"Avg length: {sum(len(d['text']) for d in documents) // len(documents)} chars")
