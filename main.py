"""
main.py — Sage entry point
Runs ingestion then starts an interactive multi-turn query loop.

Multi-turn context fix:
    Tracks players mentioned in the last answer so follow-up questions
    like "did he have a better season than LeBron?" resolve correctly.
"""
import re
import yaml
from ingestion.fetcher import fetch_all_players
from ingestion.chunker import chunk_players
from ingestion.embedder import embed_and_store
from retrieval.retriever import HybridRetriever
from generation.generator import generate


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def ingest(config):
    print("=== [1/3] Fetching NBA data ===")
    players = fetch_all_players(config)
    print("=== [2/3] Chunking documents ===")
    chunks = chunk_players(players, config)
    print("=== [3/3] Embedding into ChromaDB ===")
    embed_and_store(chunks, config)
    print("Ingestion complete.\n")


def extract_names_from_text(text: str, all_player_names: list[str]) -> list[str]:
    """
    Scans text for any known NBA player names and returns matches in order found.
    Used to build conversation-level player memory from user questions + answers.
    """
    found = []
    text_lower = text.lower()
    for name in all_player_names:
        if name.lower() in text_lower and name not in found:
            found.append(name)
    return found


def resolve_query(question: str, conversation_players: list[str]) -> str:
    """
    Rewrites follow-up questions using conversation-level player memory.
    Uses word-boundary regex to avoid mid-word substitution.

    conversation_players: all players mentioned so far, most recent first.
    """
    q = question.lower().strip()

    singular_refs = [r"\bhe\b", r"\bhis\b", r"\bhim\b",
                     r"\bthat player\b", r"\bthis player\b"]
    plural_refs = [r"\bthey\b", r"\bthem\b", r"\bboth\b",
                   r"\bthose players\b", r"\bthese players\b"]

    needs_singular = any(re.search(p, q) for p in singular_refs)
    needs_plural = any(re.search(p, q) for p in plural_refs)

    if needs_singular and len(conversation_players) >= 1:
        name = conversation_players[0]
        resolved = question
        for pattern in [r"\b[Hh]e\b", r"\b[Hh]is\b", r"\b[Hh]im\b",
                        r"\b[Tt]hat player\b", r"\b[Tt]his player\b"]:
            resolved = re.sub(pattern, name, resolved)
        return resolved

    if needs_plural and len(conversation_players) >= 2:
        names = " and ".join(conversation_players[:2])
        resolved = question
        for pattern in [r"\b[Tt]hey\b", r"\b[Tt]hem\b", r"\b[Bb]oth\b",
                        r"\b[Tt]hose players\b", r"\b[Tt]hese players\b"]:
            resolved = re.sub(pattern, names, resolved)
        return resolved

    return question


def query_loop(config):
    retriever = HybridRetriever(config)

    # Build full player name list for entity extraction
    import json
    with open(config["data"]["cache_path"]) as f:
        raw_players = json.load(f)
    all_player_names = [p["player_name"] for p in raw_players]

    print("\nSage is ready. Ask anything about NBA players.")
    print("Examples:")
    print("  - Tell me about LeBron James this season")
    print("  - How does Jokic compare to Embiid?")
    print("  - Which OKC players are efficient scorers?")
    print("  - What were Curry's stats? (then: did he shoot better than LeBron?)")
    print("Type 'quit' to exit.\n")

    # Conversation-level player memory — most recently mentioned first
    conversation_players = []

    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("Sage: See you later!")
            break
        if not question:
            continue

        # Extract any player names from the user's question
        names_in_question = extract_names_from_text(question, all_player_names)

        # Resolve pronouns using conversation memory
        resolved = resolve_query(question, conversation_players)
        if resolved != question:
            print(f"  [resolving: '{resolved}'...]")

        # Retrieve + generate
        docs = retriever.retrieve(resolved)
        answer = generate(resolved, docs, config)
        print(f"\nSage: {answer}\n")

        # Update conversation memory:
        # Add names from this question + retrieved docs, keep most recent first
        names_in_answer = extract_names_from_text(answer, all_player_names)
        newly_mentioned = names_in_question + names_in_answer

        # Prepend new names, remove duplicates, cap at 6 players
        for name in reversed(newly_mentioned):
            if name in conversation_players:
                conversation_players.remove(name)
            conversation_players.insert(0, name)
        conversation_players = conversation_players[:6]


if __name__ == "__main__":
    config = load_config()
    ingest(config)
    query_loop(config)
