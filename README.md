# Sage — NBA RAG Q&A Engine

A production-grade Retrieval-Augmented Generation (RAG) chatbot for NBA player stats.
Ask natural language questions about any NBA player and get answers grounded in real 2024-25 season data.

Built **without LangChain abstractions** — every component is implemented from scratch for full explainability.

---

## Architecture

```
Live NBA API (api.server.nbaapi.com)
        |
        v
 ingestion/fetcher.py       — paginated REST API calls, caching
        |
        v
 ingestion/chunker.py       — JSON stats → natural language documents
        |
        v
 ingestion/embedder.py      — sentence-transformers → ChromaDB vector store
        |
        v
 retrieval/retriever.py     — hybrid BM25 + dense search, merged via RRF
        |
        v
 generation/generator.py    — Ollama (Llama 3.2 local) + context prompt
        |
        v
 evaluation/eval.py         — RAGAS faithfulness scoring
        |
        v
 api/routes.py              — FastAPI /ask and /evaluate endpoints
```

---

## Stack

| Layer | Tool | Why |
|---|---|---|
| Data | REST API (nbaapi.com) | Live data, pagination, no auth required |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Local, no API cost |
| Vector DB | ChromaDB | Persistent local storage, cosine similarity |
| Sparse search | BM25 (rank-bm25) | Exact keyword matching for names/stats |
| Retrieval fusion | Reciprocal Rank Fusion (RRF) | Scale-agnostic rank merging |
| LLM | Ollama / Llama 3.2 | Fully local, no API key needed |
| Evaluation | RAGAS | Quantitative faithfulness scoring |
| API | FastAPI | Auto-generated Swagger docs |

---

## Setup

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com/download) installed and running

### Install

```bash
git clone https://github.com/quanzer/sage
cd sage

python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Mac/Linux

pip install -r requirements.txt
```

### Pull the LLM and embedding model

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

---

## Usage

### CLI — interactive chat

```bash
python main.py
```

```
Sage is ready. Ask anything about NBA players.

You: What were Curry's stats this season?
Sage: Stephen Curry averaged 24.5 PPG, shot 44.8% from the field...

You: Did he shoot better than LeBron?
  [resolving: 'Did Stephen Curry shoot better than LeBron?'...]
Sage: LeBron shot 51.3% from the field vs Curry's 44.8%...
```

### API — FastAPI server

```bash
# Make sure ollama serve is running in a separate terminal
uvicorn api.routes:app --reload --port 8000
```

Open `http://localhost:8000/docs` for the interactive Swagger UI.

**POST /ask**
```json
{
  "question": "How does Jokic compare to Embiid this season?"
}
```

**POST /evaluate** — runs RAGAS faithfulness scoring against the test set

---

## RAGAS Evaluation Results

Evaluated on 5 NBA stat queries using Llama 3.2 as the judge model:

| Question | Faithfulness |
|---|---|
| Curry's shooting stats | 0.800 |
| LeBron PPG | 0.875 |
| SGA efficiency metrics | 0.600 |
| Curry vs LeBron assists | 0.667 |
| Jokić advanced metrics | — (parse failure) |
| **Average** | **0.735** |

> Faithfulness measures whether the answer is grounded in the retrieved context.
> answer_relevancy and context_precision require a faster judge LLM (e.g. GPT-4o-mini).

---

## Project Structure

```
sage/
├── ingestion/
│   ├── fetcher.py       # Live API fetch + cache
│   ├── chunker.py       # Stats → text documents
│   └── embedder.py      # Embed + store in ChromaDB
├── retrieval/
│   └── retriever.py     # Hybrid BM25 + dense + RRF
├── generation/
│   └── generator.py     # Ollama prompt + generation
├── evaluation/
│   └── eval.py          # RAGAS faithfulness scoring
├── api/
│   └── routes.py        # FastAPI /ask /evaluate /health
├── artifacts/
│   ├── cache/           # Cached API data + ChromaDB vectors
│   └── eval_results.json
├── config.yaml          # All tunable settings
├── requirements.txt
└── main.py              # CLI entry point
```

---

## Key Design Decisions

**Why no LangChain?**
Building each component manually — fetcher, chunker, embedder, BM25 index, RRF fusion — means every piece is fully explainable. In interviews, "I built a RAG app with LangChain" is weak. "I implemented BM25 + dense hybrid retrieval merged via RRF" is strong.

**Why hybrid retrieval?**
Dense vector search finds semantically similar documents but misses exact keyword matches. BM25 nails player names ("Jokić"), team abbreviations ("OKC"), and stat terms ("VORP"). RRF merges both ranked lists without needing comparable score scales.

**Why Ollama locally?**
Zero API cost during development, fully reproducible, and demonstrates ability to deploy and manage local LLM infrastructure — a real production skill for AI Engineer roles.

---

## Configuration

All settings in `config.yaml`:

```yaml
llm:
  model: "llama3.2"        # swap for llama3.1:8b for better quality
  temperature: 0.2

retrieval:
  top_k: 5                 # chunks passed to LLM
  chunk_size: 300

embeddings:
  model: "all-MiniLM-L6-v2"
```
