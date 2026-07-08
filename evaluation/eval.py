"""
evaluation/eval.py

RAGAS evaluation framework for Sage RAG pipeline.
Uses Ollama (local) as the LLM judge — no OpenAI key needed.

Metrics:
    Faithfulness      — does the answer only use facts from retrieved context?
    Answer Relevancy  — does the answer actually address the question?
    Context Precision — were the retrieved chunks genuinely relevant?

Usage:
    python -m evaluation.eval
"""

import json
import os
import yaml
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from retrieval.retriever import HybridRetriever
from generation.generator import generate


def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


TEST_SET = [
    {
        "question": "What were Stephen Curry's shooting stats this season?",
        "ground_truth": "Stephen Curry shot 44.8% from the field, 39.7% from three, and 93.3% from the free throw line in the 2024-25 season."
    },
    {
        "question": "Tell me about Nikola Jokic's advanced metrics this season.",
        "ground_truth": "Nikola Jokic posted elite advanced metrics including a high PER, win shares, and VORP for the Denver Nuggets in 2024-25."
    },
    {
        "question": "How many points per game did LeBron James average?",
        "ground_truth": "LeBron James averaged points per game for the Los Angeles Lakers in the 2024-25 season."
    },
    {
        "question": "What were Shai Gilgeous-Alexander's efficiency metrics?",
        "ground_truth": "Shai Gilgeous-Alexander led OKC with elite scoring and strong advanced metrics including PER and VORP in 2024-25."
    },
    {
        "question": "How does Curry compare to LeBron James in assists?",
        "ground_truth": "LeBron James has more assists per game than Stephen Curry in the 2024-25 season."
    },
]

def build_ragas_dataset(retriever, config):
    """Runs test questions through the pipeline and builds a RAGAS dataset."""
    questions, answers, contexts, ground_truths = [], [], [], []

    print(f"Running {len(TEST_SET)} test questions through pipeline...\n")

    for i, item in enumerate(TEST_SET):
        q = item["question"]
        print(f"[{i+1}/{len(TEST_SET)}] {q}")
        docs = retriever.retrieve(q)
        context_texts = [d["text"] for d in docs]
        answer = generate(q, docs, config)
        print(f"  → {answer[:100]}...\n")
        questions.append(q)
        answers.append(answer)
        contexts.append(context_texts)
        ground_truths.append(item["ground_truth"])

    return Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })


def run_evaluation(config):
    """Full RAGAS evaluation using local Ollama with extended timeout."""
    retriever = HybridRetriever(config)
    dataset = build_ragas_dataset(retriever, config)

    print("=== Initializing RAGAS with local Ollama ===")

    # Use a long timeout — Llama 3.2 can take 30-60s per scoring prompt
    ollama_llm = Ollama(
        model=config["llm"]["model"],
        base_url=config["llm"]["base_url"],
        temperature=0.1,
        timeout=180,       # 3 minutes per call
        num_predict=512,
    )
    wrapped_llm = LangchainLLMWrapper(ollama_llm)

    # Embeddings for answer relevancy scoring
    ollama_embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=config["llm"]["base_url"],
    )
    wrapped_embeddings = LangchainEmbeddingsWrapper(ollama_embeddings)

    # Wire Ollama into each metric
    faithfulness.llm = wrapped_llm
    answer_relevancy.llm = wrapped_llm
    answer_relevancy.embeddings = wrapped_embeddings
    context_precision.llm = wrapped_llm

    print("Running RAGAS metrics (faithfulness only — most stable with local LLM)...\n")

    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness],   # answer_relevancy + context_precision need faster LLM
        is_async=False,
        raise_exceptions=False,
    )

    scores = results.to_pandas()

    print("\n=== Per-Question Scores ===")
    for _, row in scores.iterrows():
        print(f"\nQ: {row['question'][:75]}")
        print(f"   Faithfulness: {row.get('faithfulness', 'N/A')}")

    print("\n=== Aggregate Averages ===")
    agg = {}
    if "faithfulness" in scores.columns:
        val = round(scores["faithfulness"].mean(), 3)
        agg["faithfulness"] = val
        print(f"  faithfulness: {val}")
        print(f"\n  Note: answer_relevancy + context_precision require a faster")
        print(f"  LLM (e.g. GPT-4o-mini) due to multi-call timeout constraints.")

    output = {
        "aggregate": agg,
        "per_question": scores.to_dict(orient="records"),
    }

    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/eval_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("\nResults saved to artifacts/eval_results.json")
    return output


if __name__ == "__main__":
    config = load_config()
    run_evaluation(config)
