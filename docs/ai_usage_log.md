# AI Usage Log

Log of AI tools used during the project, as required by the course.

---

## 2026-11-30 — Step 1: project structure, database download, SQL tool

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - Folder structure: `data/`, `scripts/`, `src/`, `eval/`, `docs/`, `report/`, `tests/`.
  - `requirements.txt` with the project dependencies.
  - `src/config.py` with file paths and the default SQL row limit.
  - `scripts/download_db.py` to download the Northwind SQLite database into `data/northwind.db`.
  - `src/tools.py` with the read-only SQL tool `run_sql` (single SELECT only, automatic
    `LIMIT 50`, never raises, returns `{"ok", "rows", "error"}`).
  - `tests/test_tools.py` with 11 unit tests for the SQL tool (`python -m unittest discover tests -v`).
- **Files:** `requirements.txt`, `src/config.py`, `scripts/download_db.py`, `src/tools.py`,
  `tests/test_tools.py`, `docs/ai_usage_log.md`
- **What we changed:** Reviewed the project structure and tested the SQL tool; no changes.

---

## 2026-11-30 — Step 2: prompts, structured outputs and chains

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - `src/config.py`: model names and inference parameters per node, with the justification
    of each value as a comment (R11). Added `NUM_CTX` and Ollama JSON mode for structured nodes.
  - `src/schemas.py`: `RouteDecision` and `SQLQuery` Pydantic models (R9).
  - `src/prompts.py`: `router_prompt` (zero-shot, few-shot and chain-of-thought versions for E2),
    `sql_prompt` with the schema and 5 few-shot examples, `answer_prompt`, `concept_prompt`,
    `report_prompt` (R1, R2).
  - `src/chains.py`: `get_llm`, `invoke_structured` (parse, retry once, fall back),
    sequential `data_query_chain` (R3), parallel `report_chain` with `RunnableParallel` and
    3 fixed SQL branches (R4), `router_chain` with `RunnableBranch` (R5), simple filter
    extraction (category/country) and language detection.
  - `src/tools.py`: `run_sql` now accepts optional `params` for `?` placeholders.
  - `tests/test_chains.py`: 12 tests that do not need Ollama (few-shot SQL runs, report
    branches, filters, language detection, prompt rendering).
  - `scripts/try_chains.py`: manual smoke test of every chain with the real models.
- **Problems found while testing and how they were addressed:**
  - The 3B model answered Spanish questions in English → language detected in code and
    passed explicitly to the prompt (`{language}`).
  - The 3B model mixed up columns of `|`-separated tables in the report → rows are now
    written as `column: value`; the per-year revenue table was removed because the model
    attached wrong years to numbers.
  - Still open: the report synthesis sometimes misattributes a number (documented later
    as case 2 in `docs/failure_case.md`).
- **Files:** `src/config.py`, `src/schemas.py`, `src/prompts.py`, `src/chains.py`,
  `src/tools.py`, `tests/test_chains.py`, `scripts/try_chains.py`, `docs/ai_usage_log.md`
- **What we changed:** We reviewed what the professor's approval required for R4 and R9 and checked that the code covers it: R4 is the report route with three SQL branches run in parallel (`RunnableParallel`) and one final synthesis call; R9 is the router classifier (`RouteDecision`) and the SQL tool arguments (`SQLQuery`), both validated with Pydantic.

---

## 2026-12-01 — Step 3: LangGraph agent (router, retry loop, memory, trace)

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - `src/graph.py`: `AgentState`, 8 nodes, conditional edges for the router (R5) and the SQL
    retry loop with max 3 attempts (R7), `MemorySaver` + `thread_id` memory (R6), `--trace`
    flag, single-question CLI and interactive chat. `build_graph(max_attempts=1)` turns the
    retry loop off for experiment E3. The concept path uses a placeholder context until the
    RAG retriever is built (step 4).
  - `tests/test_graph.py`: 9 tests of the graph logic with the LLM replaced by fakes
    (`unittest.mock`): retry, give up, no retry, empty result, memory, other thread,
    report and concept paths.
  - `docs/failure_case.md`: real failure found while testing (wrong route + retry loop that
    repeated the same query), with traces before and after, causes and fixes; plus the known
    report synthesis limitation (team decision: document, do not fix).
- **Fixes made because of the failure case:**
  - `src/prompts.py`: router rules for report keywords and follow-ups, one more router
    example, two schema notes (Orders/Products link, product country), error feedback moved
    after the question.
  - `src/tools.py`: `error_hint()` (tables that have the missing column) and SQLite
    double-quoted-string fallback turned off in `run_sql`.
  - `src/chains.py`: stronger retry feedback including the hint.
  - `tests/test_tools.py`: 5 new tests (`error_hint`, unknown quoted column).
- **Files:** `src/graph.py`, `src/prompts.py`, `src/tools.py`, `src/chains.py`,
  `tests/test_graph.py`, `tests/test_tools.py`, `docs/failure_case.md`, `docs/ai_usage_log.md`
- **What we changed:** Reviewed the graph and the failure case. Team decision: document the report synthesis number errors instead of fixing them.

---

## 2026-12-01 — Step 4: glossary and RAG retriever

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - `data/glossary.md`: 25 business terms + 8 table descriptions. Each section has an
    "Also called" line with synonyms and Spanish names, a definition, how it is computed
    (tables/columns) and an example question.
  - `src/tools.py`: glossary retriever (R12). One chunk per "## " section, embeddings with
    `nomic-embed-text`, in-memory Chroma built once on first use. Hybrid search: sections
    whose title/synonyms appear in the question first, then vector search fills up to k=3.
  - `src/graph.py`: `retrieve_glossary` node now uses the retriever. `src/chains.py`:
    `concept_chain` retrieves the context itself.
  - `src/config.py`: `GLOSSARY_K = 3`. `src/prompts.py`: concept prompt keeps table and
    column names in English.
  - `tests/test_glossary.py`: 9 tests (glossary format, keyword matching without Ollama,
    retrieval with Ollama). `tests/test_graph.py`: concept path test uses a fake retriever.
  - `scripts/try_chains.py`: concept part uses the real retriever.
- **Measurements made while building it (20 test questions, 10 English + 10 Spanish):**
  - vectors only, plain text: correct section first in 15/20 (all 5 errors in Spanish);
  - vectors only, with nomic "search_document:/search_query:" prefixes: 14/20 → not used;
  - hybrid (keywords + vectors): 20/20.
  - Known limitation: paraphrases with no glossary words (e.g. "When should we buy more
    of a product from the supplier?") can still miss the right section.
- **Files:** `data/glossary.md`, `src/tools.py`, `src/graph.py`, `src/chains.py`,
  `src/config.py`, `src/prompts.py`, `tests/test_glossary.py`, `tests/test_graph.py`,
  `scripts/try_chains.py`, `docs/ai_usage_log.md`
- **What we changed:** Reviewed the glossary and the retriever measurements; no changes.

---

## 2026-12-01 — Step 5: test set, evaluation and experiments E1–E3

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - `eval/test_cases.json`: 20 cases (10 data_query, 5 concept, 5 report), 9 of them in
    Spanish. Questions differ from the few-shot examples and from the questions used to tune
    the retriever. Expected SQL returns only the columns needed to answer.
  - `eval/run_eval.py`: runs the full agent per case (new thread each), grades it, saves
    `eval/results/eval.csv` with predicted route, correct, latency, LLM calls, attempts.
    Grading: data_query compares result columns with `expected_sql` (extra columns allowed,
    numbers rounded to 2 decimals, order only if `"ordered": true`); concept/report use a
    keyword checklist plus route (and filters for reports).
  - `eval/run_experiments.py`: E1 (3 inference configs x 3 runs on generate_sql), E2 (router
    zero-shot / few-shot / chain-of-thought), E3 (retry loop on/off). CSVs in `eval/results/`.
  - `eval/experiments.ipynb`: reads the CSVs and shows the summary tables (executed once in a
    temporary environment so the outputs are saved in the notebook).
  - `tests/test_eval.py`: 8 tests (test set format, every expected_sql runs, grading functions).
  - `docs/failure_case.md`: case 3 (co04) and the re05 failure added to case 2.
- **Results:**
  - Main evaluation: 18/20 correct (data_query 10/10, concept 4/5, report 4/5), router 20/20,
    average 30.8 s per question, 2.5 LLM calls.
  - E1: deterministic 100% accuracy and same SQL in 9/10 cases; balanced 100% and 2/10;
    creative 93% and 1/10 (one syntax error, one wrong logic).
  - E2: few-shot 100% (2.07 s), zero-shot 95% (1.70 s), chain-of-thought 95% (1.94 s).
  - E3: no case needed a retry, so both variants scored 100%.
- **Files:** `eval/test_cases.json`, `eval/run_eval.py`, `eval/run_experiments.py`,
  `eval/experiments.ipynb`, `eval/results/*.csv`, `tests/test_eval.py`,
  `docs/failure_case.md`, `docs/ai_usage_log.md`
- **What we changed:** We reviewed what the course requires for the experiments (E1 inference configs, E2 router prompt versions, E3 retry loop on/off) and checked that each one is measured and saved to CSV, and we reviewed the results.

---

## 2026-12-01 — Step 5 (extra): experiment E3 with the "creative" SQL config

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - `eval/run_experiments.py`: `experiment_e3()` now takes optional SQL parameters, a number
    of runs and an output file; new command `python eval/run_experiments.py e3_creative`
    (temperature 1.0, 3 runs per variant), because with the normal config no test case
    needed a retry.
  - `eval/experiments.ipynb`: new E3 cells that separate failed queries from wrong rows.
- **Results:** with retry 93% (one failed query fixed on the 2nd attempt), without retry 90%
  (two failed queries). The 3 logic errors in dq10 are not fixed by the loop because the
  query runs without error. Only 3 failed queries in 60 runs, so the difference is small.
- **Files:** `eval/run_experiments.py`, `eval/experiments.ipynb`,
  `eval/results/e3_retry_creative.csv`, `docs/ai_usage_log.md`
- **What we changed:** We asked to run E3 again with the "creative" SQL config, because with the normal config no test case needed a retry, so the retry loop could not be compared.

---

## 2026-12-01 — Step 6: Streamlit UI, README, log review

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - `src/app.py`: Streamlit chat UI (R13). One `thread_id` per browser session (memory),
    example questions in the sidebar, "New conversation" button, and a "Details" box per
    answer with route, latency, LLM calls, SQL, result table, glossary text or report
    tables. Run with `python src/app.py` it works as the command line interface (same as
    `src/graph.py`). Checked with Streamlit's `AppTest` (headless) on two real questions.
  - `README.md`: quick start in 3 commands (plus pulling the Ollama models), routes,
    graph diagram, models and parameters, project structure, evaluation commands and
    results, limitations.
  - `docs/ai_usage_log.md`: reviewed; same format in every entry, the step 2 note now
    points to `docs/failure_case.md`.
- **Files:** `src/app.py`, `README.md`, `docs/ai_usage_log.md`
- **What we changed:** We tested the Streamlit interface for the demo.

---

## 2026-12-01 — Change of dataset: Northwind → Superstore

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - Removed Northwind: `scripts/download_db.py`, `data/northwind.db`, the Northwind test
    cases (`eval/test_cases.json` is now empty), the CSVs in `eval/results/`, the notebook
    outputs and the Northwind failure cases.
  - `scripts/download_data.sh` (Kaggle CLI download into `data/raw/`), `.gitignore`
    (`kaggle.json`, `.kaggle/`, `data/raw/`), `kaggle` and `six` in `requirements.txt`
    (the kaggle CLI 2.2.x needs `six` but does not install it).
  - `scripts/build_db.py`: finds the CSV, reads it (UTF-8, then latin-1), builds
    `data/store.db` with `customers`, `products`, `orders`, `order_items` (snake_case, ISO
    dates), prints row counts and checks total sales against the CSV (2,297,200.86 = OK).
    32 product IDs have two different names: team decision = new `product_key`.
  - `src/prompts.py`: new schema description, 5 new SQL few-shot examples (all run on the
    database), router examples, report prompt with Sales / Shipments / Profit sections.
  - `src/chains.py`: report filters are now category + region (team decision); three
    branches: sales, shipments (ship mode, days between order and ship date) and profit.
  - `data/glossary.md`: 25 Superstore terms (incl. average order value, profit margin,
    discount, ship mode, segment, region) + 4 table descriptions.
  - Updated `src/config.py`, `src/tools.py`, `src/graph.py`, `src/app.py`,
    `scripts/try_chains.py`, the unit tests, `CLAUDE.md` and `README.md`.
- **Checks:** unit tests OK (the test-set tests are skipped until new cases are written);
  one real question per route answered correctly end to end.
- **Files:** see the list above.
- **What we changed:** We asked to switch to Superstore so that the database is in English only, as the professor requested. Team decisions: a new `product_key` for the 32 repeated product IDs, category + region as report filters, and deleting the Northwind test cases. We reviewed the new schema and checked that R4 still has three parallel branches (sales, shipments, profit; Superstore has no reviews, so profit replaces them).

---

## 2026-12-01 — Superstore test set and main evaluation

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - `eval/test_cases.json`: 20 Superstore cases (10 data_query, 5 concept, 5 report; 8 in
    Spanish), different from the SQL few-shot examples. Every expected SQL was run and
    returns fewer than 50 rows.
  - Main evaluation (`eval/results/eval.csv`): 18/20 correct (data_query 10/10, concept 4/5,
    report 4/5), router 20/20, 28.5 s and 2.5 LLM calls per question on average. No case
    needed a SQL retry.
  - `docs/failure_case.md`: the two failures (co04 translated names, re01 report omissions).
  - Experiments E1–E3 were not run again.
- **Files:** `eval/test_cases.json`, `eval/results/eval.csv`, `docs/failure_case.md`,
  `docs/ai_usage_log.md`
- **What we changed:** We asked to run the test cases. Team decision: document the two failures in `docs/failure_case.md` instead of fixing them.

---

## 2026-12-03 — Experiments E1–E3 on Superstore

- **Tool used:** Claude Code (coding assistant)
- **What was produced:**
  - Ran `python eval/run_experiments.py e1 e2 e3 e3_creative`; new CSVs in `eval/results/`
    (`e1_sql_configs.csv`, `e2_router.csv`, `e3_retry.csv`, `e3_retry_creative.csv`).
  - `eval/experiments.ipynb`: executed so the tables are saved; the E3 creative note now says
    that one case needed a retry with the normal config.
  - `README.md`: experiment results table.
  - `eval/experiments.ipynb`: "Conclusions" section written from the results.
- **Results:**
  - E1: deterministic 100% accuracy and same SQL in 10/10 cases; balanced 97% and 4/10;
    creative 97% and 2/10.
  - E2: zero-shot 95% (one data question routed to report), few-shot 100%,
    chain-of-thought 100%; about 1.8–1.9 s per question.
  - E3: with retry 100%, without retry 90%. In dq01 the first query filtered "order_date"
    in "order_items" without joining "orders"; the retry added the join.
  - E3 creative (3 runs): with retry 100%, without retry 97%.
- **Files:** `eval/results/*.csv`, `eval/experiments.ipynb`, `README.md`, `docs/ai_usage_log.md`
- **What we changed:** We asked to run the experiments again on Superstore for the presentation, and to write the notebook conclusions from the results.
