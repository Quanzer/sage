"""
api/routes.py

FastAPI backend for Sage. Exposes two endpoints:
    POST /ask       — takes a question, returns an answer
    POST /evaluate  — runs RAGAS eval suite, returns scores
    GET  /health    — confirms the service is running

Usage:
    uvicorn api.routes:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import yaml
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retrieval.retriever import HybridRetriever
from generation.generator import generate


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


app = FastAPI(title="Sage NBA RAG API", version="1.0.0")

# Allow React frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load retriever once at startup (expensive — don't rebuild per request)
config = load_config()
retriever = HybridRetriever(config)


# --- Request/Response models ---

class AskRequest(BaseModel):
    question: str
    conversation_history: list[str] = []  # previous questions for context


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]  # player names + teams retrieved
    question_resolved: str  # the query actually used (after pronoun resolution)


class EvalResponse(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_precision: float


# --- Endpoints ---

@app.get("/health")
def health():
    return {"status": "ok", "model": config["llm"]["model"]}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Retrieve relevant documents
    docs = retriever.retrieve(question)
    if not docs:
        raise HTTPException(status_code=404, detail="No relevant player data found.")

    # Generate answer via Ollama
    answer = generate(question, docs, config)

    # Build source list for frontend display
    sources = [
        {"player": d["metadata"]["player_name"], "team": d["metadata"]["team"]}
        for d in docs
    ]

    return AskResponse(
        answer=answer,
        sources=sources,
        question_resolved=question,
    )


@app.post("/evaluate", response_model=EvalResponse)
def evaluate_pipeline():
    """
    Runs the RAGAS evaluation suite against the test set.
    Takes ~2-3 minutes since it runs 5 full RAG queries + scoring.
    """
    try:
        from evaluation.eval import run_evaluation
        results = run_evaluation(config)
        agg = results["aggregate"]
        return EvalResponse(
            faithfulness=agg["faithfulness"],
            answer_relevancy=agg["answer_relevancy"],
            context_precision=agg["context_precision"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {e}")
