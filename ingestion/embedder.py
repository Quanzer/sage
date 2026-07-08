"""
ingestion/embedder.py

Embeds chunked player documents and stores them in ChromaDB.
Uses sentence-transformers locally — no API key needed.

Design decisions:
    - all-MiniLM-L6-v2: fast, lightweight, good semantic quality for sports stats
    - ChromaDB: local vector store with persistent disk storage
    - Metadata stored alongside vectors for filtering (e.g. by team, position)

Data flow:
    list of {text, metadata} dicts --> embedder.py --> ChromaDB on disk
"""

import yaml
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_chroma_collection(config: dict) -> chromadb.Collection:
    """
    Initializes ChromaDB client and returns the collection.
    Creates it if it doesn't exist, connects to existing if it does.
    """
    chroma_client = chromadb.PersistentClient(
        path=config["chroma"]["persist_directory"]
    )

    collection = chroma_client.get_or_create_collection(
        name=config["chroma"]["collection_name"],
        metadata={"hnsw:space": "cosine"}  # cosine similarity for semantic search
    )

    return collection


def embed_and_store(documents: list[dict], config: dict) -> chromadb.Collection:
    """
    Embeds all documents and upserts them into ChromaDB.

    Uses upsert (not insert) so re-running won't create duplicates.
    Batches embeddings for memory efficiency.

    Args:
        documents: List of {text, metadata} dicts from chunker
        config: Loaded config.yaml

    Returns:
        The populated ChromaDB collection
    """
    collection = get_chroma_collection(config)

    # Check if already populated
    existing_count = collection.count()
    if existing_count >= len(documents):
        print(f"ChromaDB already has {existing_count} documents. Skipping embedding.")
        return collection

    print(f"Loading embedding model: {config['embeddings']['model']}")
    model = SentenceTransformer(config["embeddings"]["model"])

    # Prepare data for ChromaDB
    ids = []
    texts = []
    metadatas = []

    for i, doc in enumerate(documents):
        # Use index as suffix to guarantee uniqueness
        # Some players appear multiple times (traded mid-season, duplicate API entries)
        unique_id = f"{doc['metadata']['player_id']}_{doc['metadata']['team']}_{i}"
        ids.append(unique_id)
        texts.append(doc["text"])
        # ChromaDB metadata values must be str, int, float, or bool
        metadatas.append({
            "player_name": doc["metadata"]["player_name"],
            "team": doc["metadata"]["team"],
            "position": doc["metadata"]["position"],
            "season": int(doc["metadata"]["season"]),
        })

    # Embed in batches of 64 to avoid memory issues
    batch_size = 64
    all_embeddings = []

    print(f"Embedding {len(texts)} documents...")
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches"):
        batch = texts[i:i + batch_size]
        embeddings = model.encode(batch, show_progress_bar=False).tolist()
        all_embeddings.extend(embeddings)

    # Upsert into ChromaDB
    print("Storing in ChromaDB...")
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=all_embeddings,
        metadatas=metadatas,
    )

    print(f"ChromaDB collection '{config['chroma']['collection_name']}' now has {collection.count()} documents.")
    return collection


def query_collection(query: str, config: dict, n_results: int = None) -> dict:
    """
    Quick test helper — runs a raw vector search against the collection.
    The real retriever (retrieval/retriever.py) handles hybrid search.

    Args:
        query: Natural language question
        config: Loaded config.yaml
        n_results: How many results to return

    Returns:
        ChromaDB query results dict
    """
    if n_results is None:
        n_results = config["retrieval"]["top_k"]

    model = SentenceTransformer(config["embeddings"]["model"])
    query_embedding = model.encode([query]).tolist()

    collection = get_chroma_collection(config)
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )
    return results


if __name__ == "__main__":
    import json
    from ingestion.chunker import chunk_players

    config = load_config()

    # Load cached player data
    with open(config["data"]["cache_path"], "r") as f:
        players = json.load(f)

    # Chunk then embed
    documents = chunk_players(players, config)
    collection = embed_and_store(documents, config)

    # Test a query
    print("\n--- Test query ---")
    query = "Who is the best point guard this season?"
    print(f"Query: {query}\n")

    results = query_collection(query, config, n_results=3)

    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )):
        print(f"Result {i+1}: {meta['player_name']} ({meta['team']}) — similarity: {round(1 - dist, 3)}")
        print(doc[:200])
        print()
