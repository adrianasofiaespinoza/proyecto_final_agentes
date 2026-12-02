"""Central configuration: file paths, model names and inference parameters per node (R11).

Nodes never hard-code a model name or a temperature: they call chains.get_llm("<node>"),
which reads the values from NODE_CONFIG below.
"""

from pathlib import Path

# Project root = the folder that contains src/, data/, eval/, ...
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"      # Superstore CSV from Kaggle
DB_PATH = PROJECT_ROOT / "data" / "store.db"      # SQLite database built by scripts/build_db.py
GLOSSARY_PATH = PROJECT_ROOT / "data" / "glossary.md"

# Number of glossary sections given to the concept prompt. 3 = the asked term plus
# related ones (e.g. "profit margin" also brings "profit"), short enough for 3B.
GLOSSARY_K = 3

# Maximum number of rows returned by the SQL tool when the query has no LIMIT.
SQL_DEFAULT_LIMIT = 50

# Maximum number of SQL attempts in the retry loop (R7).
MAX_SQL_ATTEMPTS = 3

# Ollama models (open-weight, run locally, R10).
SMALL_MODEL = "qwen2.5:3b"          # router, answers, explanations, report synthesis
SQL_MODEL = "qwen2.5-coder:7b"      # SQL generation
EMBEDDING_MODEL = "nomic-embed-text"  # embeddings for the glossary RAG

# Context window (tokens) sent to Ollama. The SQL prompt (schema + few-shot examples +
# format instructions + history) is about 2,000 tokens, so 4096 leaves room for the
# question and the answer without using too much RAM on a 16 GB laptop.
NUM_CTX = 4096

# Inference parameters per node (R11).
# - temperature: randomness of the next-token choice (0 = always the most likely token).
# - top_p: only sample from the smallest set of tokens whose probabilities add up to p.
# - top_k: only sample from the k most likely tokens.
# - json_mode: Ollama constrains the output to valid JSON (used for structured outputs, R9).
NODE_CONFIG = {
    # Classification must be stable: the same question must always get the same route.
    "router": {
        "model": SMALL_MODEL, "temperature": 0.0, "top_p": 0.9, "top_k": 20, "json_mode": True,
    },
    # SQL needs exact syntax and exact column names, so randomness is kept very low.
    "generate_sql": {
        "model": SQL_MODEL, "temperature": 0.1, "top_p": 0.9, "top_k": 20, "json_mode": True,
    },
    # Natural wording, but it must stay faithful to the numbers in the result rows.
    "write_answer": {
        "model": SMALL_MODEL, "temperature": 0.5, "top_p": 0.9, "top_k": 40, "json_mode": False,
    },
    # Clear explanations based on the retrieved glossary text.
    "explain_concept": {
        "model": SMALL_MODEL, "temperature": 0.5, "top_p": 0.9, "top_k": 40, "json_mode": False,
    },
    # A readable summary of three result tables; a bit more freedom in the wording.
    "synthesize_report": {
        "model": SMALL_MODEL, "temperature": 0.6, "top_p": 0.9, "top_k": 40, "json_mode": False,
    },
}
