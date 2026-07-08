"""
ingestion/chunker.py

Converts raw player stat dicts into human-readable text documents.
This is a critical step — the LLM and embedding model need natural language,
not raw JSON keys and numbers.

Design decision: one document per player, structured in sections.
This keeps each chunk self-contained and semantically coherent.

Data flow:
    artifacts/cache/players.json --> chunker.py --> list of text documents
"""

import json
import yaml
from typing import Optional


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def pct(value: Optional[float], decimals: int = 1) -> str:
    """Converts a decimal like 0.519 to '51.9%'. Returns 'N/A' if None."""
    if value is None:
        return "N/A"
    return f"{round(value * 100, decimals)}%"


def stat(value, suffix: str = "", default: str = "N/A") -> str:
    """Formats a stat value with optional suffix. Returns default if None."""
    if value is None:
        return default
    return f"{value}{suffix}"


def player_to_document(player: dict) -> dict:
    """
    Converts a single player stat dict into a structured text document.

    Returns a dict with:
        - text: the full natural language document (what gets embedded)
        - metadata: player name, team, id (used for filtering/display)
    """
    name = player.get("playerName", "Unknown")
    team = player.get("team", "N/A")
    position = player.get("position", "N/A")
    age = player.get("age", "N/A")
    season = player.get("season", "N/A")
    season_display = f"{int(season)-1}-{str(season)[2:]}" if isinstance(season, int) else season
    games = player.get("games", "N/A")
    games_started = player.get("gamesStarted", "N/A")

    # --- Scoring ---
    points = player.get("points", 0)
    ppg = round(points / games, 1) if games else 0
    fg = player.get("fieldGoals", 0)
    fga = player.get("fieldAttempts", 0)
    fg_pct = pct(player.get("fieldPercent"))
    three_fg = player.get("threeFg", 0)
    three_fga = player.get("threeAttempts", 0)
    three_pct = pct(player.get("threePercent"))
    ft = player.get("ft", 0)
    fta = player.get("ftAttempts", 0)
    ft_pct = pct(player.get("ftPercent"))
    efg_pct = pct(player.get("effectFgPercent"))

    # --- Rebounds / Assists / Defense ---
    total_rb = player.get("totalRb", 0)
    off_rb = player.get("offensiveRb", 0)
    def_rb = player.get("defensiveRb", 0)
    rpg = round(total_rb / games, 1) if games else 0
    assists = player.get("assists", 0)
    apg = round(assists / games, 1) if games else 0
    steals = player.get("steals", 0)
    blocks = player.get("blocks", 0)
    turnovers = player.get("turnovers", 0)
    fouls = player.get("personalFouls", 0)

    # --- Advanced ---
    per = player.get("per")
    ts_pct = pct(player.get("tsPercent"))
    usage = player.get("usagePercent")
    win_shares = player.get("winShares")
    vorp = player.get("vorp")
    assist_pct = player.get("assistPercent")
    block_pct = player.get("blockPercent")
    steal_pct = player.get("stealPercent")
    bpm = player.get("box")  # Box Plus/Minus

    # Build the natural language document in sections
    text = f"""Player: {name}
Team: {team} | Position: {position} | Age: {age} | Season: {season_display}
Games Played: {games} | Games Started: {games_started}

SCORING
Points Per Game: {ppg} PPG ({points} total)
Field Goals: {fg}/{fga} ({fg_pct})
Three-Pointers: {three_fg}/{three_fga} ({three_pct})
Free Throws: {ft}/{fta} ({ft_pct})
Effective FG%: {efg_pct}

REBOUNDING & PLAYMAKING
Rebounds Per Game: {rpg} RPG ({total_rb} total | {off_rb} offensive, {def_rb} defensive)
Assists Per Game: {apg} APG ({assists} total)
Steals: {steals} | Blocks: {blocks} | Turnovers: {turnovers} | Fouls: {fouls}

ADVANCED METRICS
Player Efficiency Rating (PER): {stat(per)}
True Shooting %: {ts_pct}
Usage Rate: {stat(usage, '%')}
Win Shares: {stat(win_shares)}
VORP (Value Over Replacement): {stat(vorp)}
Box Plus/Minus (BPM): {stat(bpm)}
Assist %: {stat(assist_pct, '%')} | Block %: {stat(block_pct, '%')} | Steal %: {stat(steal_pct, '%')}"""

    return {
        "text": text,
        "metadata": {
            "player_id": player.get("playerId"),
            "player_name": name,
            "team": team,
            "position": position,
            "season": season,
        }
    }


def chunk_players(players: list[dict], config: dict) -> list[dict]:
    """
    Converts all player dicts into text documents.

    Args:
        players: Raw player stat dicts from fetcher
        config: Loaded config.yaml

    Returns:
        List of document dicts with 'text' and 'metadata' keys
    """
    documents = []

    for player in players:
        doc = player_to_document(player)
        documents.append(doc)

    print(f"Chunked {len(documents)} player documents.")
    return documents


if __name__ == "__main__":
    import json

    config = load_config()

    # Load cached player data
    with open(config["data"]["cache_path"], "r") as f:
        players = json.load(f)

    documents = chunk_players(players, config)

    # Show sample output
    print("\n--- Sample document ---\n")
    print(documents[0]["text"])
    print("\n--- Metadata ---")
    print(documents[0]["metadata"])
    print(f"\nTotal documents: {len(documents)}")
    print(f"Avg document length: {sum(len(d['text']) for d in documents) // len(documents)} chars")
