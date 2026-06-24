sage/
├── ingestion/
│   ├── fetcher.py       # Step 1: Pull player/game data from nba_api
│   ├── chunker.py       # Step 2: Split stats into text chunks
│   └── embedder.py      # Step 3: Embed chunks → store in ChromaDB
│
├── retrieval/
│   ├── retriever.py     # Hybrid dense (ChromaDB) + sparse (BM25) search
│   └── reranker.py      # Optional: cross-encoder re-ranking
│
├── generation/
│   └── generator.py     # LLM call with retrieved context → answer
│
├── evaluation/
│   └── eval.py          # RAGAS metrics: faithfulness, context precision, relevancy
│
├── api/
│   └── routes.py        # FastAPI endpoints: /ask, /evaluate
│
├── ui/                  # React frontend (built later)
│
├── artifacts/
│   └── cache/
│       ├── chroma/      # ChromaDB vector store (auto-created)
│       └── players.json # Cached raw API data
│
├── data/                # Any static test datasets / eval sets
├── .env                 # API keys (never commit this)
├── config.yaml          # All tunable settings
├── requirements.txt
├── main.py              # Entry point: ingest → query loop
└── README.md
