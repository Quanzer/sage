"""
generation/generator.py
Calls Ollama with retrieved context to generate an answer.
"""
import requests
import yaml


def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_prompt(query, context_docs):
    blocks = []
    for i, doc in enumerate(context_docs):
        name = doc["metadata"]["player_name"]
        team = doc["metadata"]["team"]
        blocks.append(f"[Doc {i+1}] {name} ({team})\n{doc['text']}")
    context_str = "\n\n---\n\n".join(blocks)
    return f"""You are Sage, an expert NBA analyst chatbot.
Answer using ONLY the stats in the documents below.
If a stat is not in the documents, say "that stat is not available in my data" — do NOT reference external sources, websites, or invent numbers.
Never cite Basketball-Reference, ESPN, or any external site. Only use what is explicitly in the documents below.

=== PLAYER DOCUMENTS ===
{context_str}

=== QUESTION ===
{query}

=== ANSWER ==="""


def call_ollama(prompt, config):
    url = f"{config['llm']['base_url']}/api/generate"
    payload = {
        "model": config["llm"]["model"],
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": config["llm"]["temperature"],
            "num_predict": config["llm"]["max_tokens"],
        }
    }
    try:
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["response"].strip()
    except requests.exceptions.ConnectionError:
        return "Error: Ollama is not running. Run: ollama serve"
    except requests.exceptions.Timeout:
        return "Error: Ollama timed out. Model may still be loading."
    except Exception as e:
        return f"Error: {e}"


def generate(query, context_docs, config):
    if not context_docs:
        return "I couldn't find relevant player data for that query."
    prompt = build_prompt(query, context_docs)
    return call_ollama(prompt, config)
