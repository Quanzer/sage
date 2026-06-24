"""
main.py — Entry point for Sage
Run ingestion pipeline, then drop into a query loop.
"""
import yaml
from ingestion.fetcher import fetch_players
from ingestion.chunker import chunk_players
from ingestion.embedder import embed_and_store
from retrieval.retriever import retrieve
from generation.generator import generate

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def ingest(config):
    print("=== [1/3] Fetching NBA data ===")
    players = fetch_players(config)

    print("=== [2/3] Chunking into documents ===")
    chunks = chunk_players(players, config)

    print("=== [3/3] Embedding & storing in ChromaDB ===")
    embed_and_store(chunks, config)
    print("Ingestion complete.\n")

def query_loop(config):
    print("Sage is ready. Ask me anything about NBA players.")
    print("Type 'quit' to exit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        # Retrieve relevant chunks
        context_chunks = retrieve(question, config)

        # Generate answer
        answer = generate(question, context_chunks, config)
        print(f"\nSage: {answer}\n")

if __name__ == "__main__":
    config = load_config()
    ingest(config)
    query_loop(config)
