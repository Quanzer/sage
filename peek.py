import json
data = json.load(open('artifacts/cache/players.json'))
print(f"Total players: {len(data)}")
print("\nSample player (index 0):")
print(json.dumps(data[0], indent=2))
print("\nSample player (index 1):")
print(json.dumps(data[1], indent=2))
