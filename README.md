# Sage 🏀

Sage is a Retrieval-Augmented Generation (RAG) engine designed to provide accurate NBA analytics through natural language conversations.

Instead of relying on an LLM's pre-trained knowledge, Sage retrieves relevant basketball data from an indexed knowledge base and generates responses grounded in real statistics.

The project demonstrates an end-to-end AI engineering pipeline:

- Data ingestion and processing
- Document chunking and embedding generation
- Vector database storage and retrieval
- Hybrid search (semantic + keyword retrieval)
- Local LLM inference with Ollama
- RAG evaluation and performance benchmarking
- FastAPI backend deployment