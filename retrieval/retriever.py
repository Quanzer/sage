"""
retrieval/retriever.py

Hybrid retrieval: dense vector search (ChromaDB) + sparse keyword search (BM25).
Results merged using Reciprocal Rank Fusion (RRF).

Design philosophy:
    RAG retrieves *relevant documents* — the LLM reasons over them.
    This retriever finds the most relevant player documents for a query.
    The generator (Ollama) then synthesizes the answer from those documents.

    Good queries for this system:
        "Tell me about LeBron James this season"
        "How does Jokić compare to Embiid?"
        "Which Lakers players are efficient scorers?"
        "Explain SGA's shooting splits"

Data flow:
    query --> dense search (ChromaDB) + sparse search (BM25)
          --> Reciprocal Rank Fusion
          --> top-k documents passed to LLM
"""

import yaml
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class HybridRetriever:
    """
    Combines dense vector search with BM25 sparse search via RRF fusion.
    Built without LangChain so every component is fully explainable.
    """

    def __init__(self, config: dict):
        self.config = config
        self.top_k = config["retrieval"]["top_k"]

        # --- Dense retrieval setup ---
        self.chroma_client = chromadb.PersistentClient(
            path=config["chroma"]["persist_directory"]
        )
        self.collection = self.chroma_client.get_collection(
            name=config["chroma"]["collection_name"]
        )

        self.embed_model = SentenceTransformer(config["embeddings"]["model"])

        # --- Sparse retrieval setup ---
        # BM25 needs all documents in memory as tokenized word lists
        all_docs = self.collection.get(include=["documents", "metadatas"])
        self.all_texts = all_docs["documents"]
        self.all_metadatas = all_docs["metadatas"]

        tokenized = [doc.lower().split() for doc in self.all_texts]
        self.bm25 = BM25Okapi(tokenized)

    def dense_search(self, query: str, n_results: int) -> list[dict]:
        """
        Semantic vector search — finds documents similar in meaning to the query.
        Good for: "efficient scorer", "playmaking center", "defensive specialist"
        """
        query_embedding = self.embed_model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            hits.append({
                "text": doc,
                "metadata": meta,
                "score": round(1 - dist, 4),
                "source": "dense"
            })
        return hits

    def sparse_search(self, query: str, n_results: int) -> list[dict]:
        """
        BM25 keyword search — finds documents with exact term matches.
        Good for: player names ("LeBron"), teams ("OKC"), stats ("VORP", "PER")
        """
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:n_results]

        hits = []
        for idx in top_indices:
            hits.append({
                "text": self.all_texts[idx],
                "metadata": self.all_metadatas[idx],
                "score": round(float(scores[idx]), 4),
                "source": "sparse"
            })
        return hits

    def reciprocal_rank_fusion(
        self,
        dense_hits: list[dict],
        sparse_hits: list[dict],
        k: int = 60
    ) -> list[dict]:
        """
        Merges two ranked lists using Reciprocal Rank Fusion (RRF).

        RRF score = 1/(k + rank) summed across all lists.
        k=60 is the standard constant from the original RRF paper.

        Why RRF over score averaging:
            Dense and sparse scores are on completely different scales.
            RRF only uses rank position, making it scale-agnostic.
        """
        rrf_scores = {}
        doc_store = {}

        for rank, hit in enumerate(dense_hits):
            key = hit["metadata"]["player_name"] + "_" + hit["metadata"]["team"]
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
            doc_store[key] = hit

        for rank, hit in enumerate(sparse_hits):
            key = hit["metadata"]["player_name"] + "_" + hit["metadata"]["team"]
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
            doc_store[key] = hit

        sorted_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)

        results = []
        for key in sorted_keys[:self.top_k]:
            doc = doc_store[key]
            doc["rrf_score"] = round(rrf_scores[key], 4)
            results.append(doc)

        return results

    def retrieve(self, query: str) -> list[dict]:
        """
        Main entry point. Runs hybrid search and returns top-k documents.

        Args:
            query: Natural language question from the user

        Returns:
            List of top-k document dicts with text, metadata, and rrf_score
        """
        candidate_pool = self.top_k * 3

        dense_hits = self.dense_search(query, n_results=candidate_pool)
        sparse_hits = self.sparse_search(query, n_results=candidate_pool)
        fused = self.reciprocal_rank_fusion(dense_hits, sparse_hits)

        return fused


def retrieve(query: str, config: dict) -> list[dict]:
    """Stateless wrapper for use in main.py."""
    retriever = HybridRetriever(config)
    return retriever.retrieve(query)


if __name__ == "__main__":
    config = load_config()
    retriever = HybridRetriever(config)

    test_queries = [
        "Tell me about LeBron James this season",
        "How does Nikola Jokic compare to Joel Embiid?",
        "Which OKC players are efficient scorers?",
        "Shai Gilgeous-Alexander stats and advanced metrics",
        "Best three point shooters on the Celtics",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        results = retriever.retrieve(query)
        for i, r in enumerate(results):
            meta = r["metadata"]
            print(f"  {i+1}. {meta['player_name']} ({meta['team']}) "
                  f"| RRF: {r['rrf_score']} | via: {r['source']}")
