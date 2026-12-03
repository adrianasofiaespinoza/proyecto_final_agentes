# Ask Your Store Data

An AI assistant that answers business questions in plain language (English or Spanish) about
the **Superstore** dataset, a US retailer of furniture, office supplies and technology,
with customers, products, orders, sales, discounts and profit. It runs fully on a laptop with local open-weight models
(Ollama), built with LangChain and LangGraph.

Final project for the AI Agents course — Tamya Chilcañan and Adriana Espinoza.

## Quick start

**Prerequisites:**

- Python 3.10+ and [Ollama](https://ollama.com) running, with these models:

  ```bash
  ollama pull qwen2.5:3b && ollama pull qwen2.5-coder:7b && ollama pull nomic-embed-text
  ```

- A Kaggle API token to download the data: on kaggle.com go to **Settings → API → Create New
  Token** and save the downloaded `kaggle.json` in `~/.kaggle/` (on Windows
  `C:\Users\<you>\.kaggle\`). Never put this file inside the project.

Then:

```bash
pip install -r requirements.txt
bash scripts/download_data.sh      # Superstore CSV -> data/raw/
python scripts/build_db.py         # CSV -> data/store.db (SQLite)
streamlit run src/app.py
```

Open the URL that Streamlit prints (usually http://localhost:8501) and ask a question.

No web UI? Use the command line:

```bash
python src/app.py --question "Which 5 states had the most orders?"
python src/app.py                     # interactive chat with memory
python src/app.py --trace --question "Dame un resumen de muebles en la región oeste"   # print every node
```

On a CPU-only laptop an answer takes about 15–60 seconds. The first question is slower
because Ollama loads the models into memory.

## What it can answer

| Route | Example | What happens |
|---|---|---|
| `data_query` | "¿Cuáles son los 5 clientes que más han comprado?" | The model writes a SQL query, the agent runs it (read-only) and explains the rows. If the query fails, the error is sent back to the model (up to 3 attempts). |
| `concept` | "What does profit margin mean?" | Retrieves the matching entries of a business glossary (RAG) and explains the term. |
| `report` | "Dame un resumen de muebles en la región oeste" | Runs three fixed query groups in parallel (sales; shipments by ship mode and days to ship; profit), filtered by category and region, and writes a short report. |

The conversation has memory, so follow-ups like "And for furniture?" work.

## Data

`scripts/build_db.py` splits the Superstore CSV (one row per order line) into 4 SQLite tables
with English snake_case columns and ISO dates:

| Table | Columns |
|---|---|
| `customers` | customer_id (PK), customer_name, segment |
| `products` | product_key (PK), product_id, product_name, category, sub_category |
| `orders` | order_id (PK), order_date, ship_date, ship_mode, customer_id, country, city, state, postal_code, region |
| `order_items` | row_id (PK), order_id, product_key, sales, quantity, discount, profit |

In the CSV, 32 product IDs are used for two different products, so `products` has its own
integer key `product_key` (one row per product ID + name pair). The script prints the rows per
table and checks that the total sales match the CSV.

## How it works

```
START → router ─┬─ data_query → generate_sql → execute_sql → check_sql ─┬─ ok → write_answer → END
                │                    ▲                                  │
                │                    └──── error and attempts < 3 ──────┘
                │                                                       └─ 3 attempts → write_answer
                ├─ concept → retrieve_glossary → explain_concept → END
                └─ report → parallel_report → synthesize_report → END
```

- **Router:** an LLM call that returns a validated `RouteDecision` (Pydantic), with few-shot
  examples. LangGraph conditional edges follow its decision.
- **SQL tool:** the database is opened read-only; only one `SELECT` is allowed; `LIMIT 50` is
  added; errors are returned, never raised. Error messages include a hint computed from the
  real schema (e.g. which tables have the missing column).
- **Glossary RAG:** `data/glossary.md` (25 business terms + one entry per table) in a Chroma
  vector store with `nomic-embed-text` embeddings, plus exact matching of the term names and
  their Spanish synonyms.
- **Parallel report:** a LangChain `RunnableParallel` with three branches, then one LLM call
  that writes the summary.
- **Memory:** LangGraph `MemorySaver` with one `thread_id` per conversation.

### Models and inference parameters (`src/config.py`)

| Node | Model | Temperature | Top-p | Top-k |
|---|---|---|---|---|
| router | qwen2.5:3b | 0.0 | 0.9 | 20 |
| generate_sql | qwen2.5-coder:7b | 0.1 | 0.9 | 20 |
| write_answer | qwen2.5:3b | 0.5 | 0.9 | 40 |
| explain_concept | qwen2.5:3b | 0.5 | 0.9 | 40 |
| synthesize_report | qwen2.5:3b | 0.6 | 0.9 | 40 |

Embeddings: `nomic-embed-text`. The reasons for each value are written as comments in
`src/config.py`.

## Project structure

```
data/          raw/ (downloaded CSV), store.db (built) and glossary.md (RAG source)
scripts/       download_data.sh, build_db.py, try_chains.py (tries each chain alone)
src/
  config.py    model names and inference parameters per node
  schemas.py   Pydantic models: RouteDecision, SQLQuery
  prompts.py   prompt templates, few-shot examples, database schema text
  chains.py    LangChain chains: sequential, parallel report, router
  tools.py     SQL tool and glossary retriever
  graph.py     LangGraph state, nodes, edges, memory, --trace
  app.py       Streamlit UI and CLI entry point
eval/          test cases, evaluation script, experiments and their results
tests/         unit tests (most of them need no LLM)
docs/          failure cases and AI usage log
report/        project report
```

## Evaluation

```bash
python eval/run_eval.py                    # 20 test cases -> eval/results/eval.csv
python eval/run_experiments.py e1          # SQL generation: 3 inference configs x 3 runs
python eval/run_experiments.py e2          # router: zero-shot vs few-shot vs chain-of-thought
python eval/run_experiments.py e3          # retry loop on vs off
python eval/run_experiments.py e3_creative # retry loop on vs off, with a high SQL temperature
python -m unittest discover tests          # unit tests
```

`eval/experiments.ipynb` reads the CSVs in `eval/results/` and shows the tables.
Last run (2026-12-01): 18 / 20 correct (data_query 10/10, concept 4/5, report 4/5), router
20 / 20, 28.5 s and 2.5 LLM calls per question on average. Failures are described in
`docs/failure_case.md`.

Experiments (2026-12-03, Superstore):

| Experiment | Result |
|---|---|
| E1 SQL configs (10 cases x 3 runs) | deterministic 100% (same SQL 10/10), balanced 97% (4/10), creative 97% (2/10) |
| E2 router prompt (20 cases) | zero-shot 95%, few-shot 100%, chain-of-thought 100% (about 1.8–1.9 s each) |
| E3 retry loop (10 cases) | with retry 100%, without retry 90% (one query fixed on the 2nd attempt) |
| E3 with creative SQL config (x 3 runs) | with retry 100%, without retry 97% |

## Limitations

- Small models (3B) can misread numbers in the report summary or translate column names in
  Spanish answers.
- The retry loop only catches queries that fail or return nothing; a query that runs but
  answers a different question is not detected.
- The data is in English; Spanish category and region names are translated by the prompt and
  by a small alias list in `src/chains.py`.
