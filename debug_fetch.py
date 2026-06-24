import inspect
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players

# 1. Check PlayerGameLog signature
print("=== PlayerGameLog signature ===")
print(inspect.signature(playergamelog.PlayerGameLog))

# 2. Try fetching LeBron directly — simplest possible call, no custom headers
print("\n=== Fetching LeBron James directly ===")
lebron = next(p for p in players.get_players() if p["full_name"] == "LeBron James")
print(f"Player ID: {lebron['id']}")

log = playergamelog.PlayerGameLog(
    player_id=lebron["id"],
    season="2024-25",
    timeout=30
)

df = log.get_data_frames()[0]
print(f"Games returned: {len(df)}")
print(df.head(3))
