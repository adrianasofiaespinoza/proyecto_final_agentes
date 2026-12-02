"""LLM building blocks and chains.

- get_llm: builds a ChatOllama model from the per-node settings in config.py (R11).
- invoke_structured: runs prompt -> LLM -> PydanticOutputParser, retries once, then falls
  back to a safe default (R9).
- data_query_chain: sequential chain question -> SQL -> rows -> answer (R3).
- report_chain: three fixed SQL branches run in parallel with RunnableParallel, then one
  LLM call writes the report (R4).
- router_chain: classifies the question and sends it to one of three chains (R5).
  The final agent does the same routing with a LangGraph conditional edge (graph.py).

The single-step functions (route_question, generate_sql_query, write_answer, ...) are also
used as nodes of the LangGraph agent.
"""

import re
from operator import itemgetter

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama

from config import NODE_CONFIG, NUM_CTX
from prompts import answer_prompt, concept_prompt, report_prompt, router_prompts, sql_prompt
from schemas import RouteDecision, SQLQuery
from tools import error_hint, format_glossary, run_sql, search_glossary

NO_HISTORY = "(no previous messages)"


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
def get_llm(node: str, **overrides) -> ChatOllama:
    """Create the Ollama chat model for one node.

    overrides lets experiment E1 change e.g. the temperature without editing config.py.
    """
    cfg = {**NODE_CONFIG[node], **overrides}
    return ChatOllama(
        model=cfg["model"],
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        top_k=cfg["top_k"],
        num_ctx=NUM_CTX,
        format="json" if cfg["json_mode"] else None,
    )


def invoke_structured(prompt, node: str, schema, inputs: dict, default, **llm_overrides):
    """Run prompt -> LLM -> PydanticOutputParser and return a validated object.

    If the output cannot be parsed, try once more. If it fails again, return `default`.
    Returns a tuple (result, llm_calls, used_fallback).
    """
    parser = PydanticOutputParser(pydantic_object=schema)
    chain = (
        prompt.partial(format_instructions=parser.get_format_instructions())
        | get_llm(node, **llm_overrides)
        | parser
    )
    for attempt in (1, 2):
        try:
            return chain.invoke(inputs), attempt, False
        except OutputParserException as exc:
            print(f"[{node}] could not parse the output (attempt {attempt}): {exc}")
    print(f"[{node}] using the fallback value: {default!r}")
    return default, 2, True


def rows_to_text(rows: list[dict], max_rows: int = 20) -> str:
    """Format result rows for the LLM prompts, one numbered line per row.

    Each value is written next to its column name ("Revenue: 6937428.0"). Small models
    misread wide tables with "|" separators (they mixed up columns), this format avoids it.
    """
    if not rows:
        return "(no rows)"
    lines = []
    for i, row in enumerate(rows[:max_rows], start=1):
        lines.append(f"{i}. " + ", ".join(f"{col}: {value}" for col, value in row.items()))
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows)")
    return "\n".join(lines)


SPANISH_WORDS = {
    "qué", "que", "cuál", "cuáles", "cuántos", "cuántas", "cuánto", "cómo", "dónde", "quién",
    "quiénes", "los", "las", "del", "por", "para", "con", "son", "hay", "es", "y", "el", "la",
    "de", "en", "resumen", "informe", "productos", "pedidos", "clientes", "ventas",
}


def detect_language(question: str) -> str:
    """Return "Spanish" or "English". The 3B model often answers Spanish questions in
    English, so the language is detected in code and given to the prompt explicitly."""
    text = question.lower()
    if "¿" in text or "¡" in text or any(ch in text for ch in "ñáéíóú"):
        return "Spanish"
    words = re.findall(r"\w+", text)
    spanish = sum(word in SPANISH_WORDS for word in words)
    return "Spanish" if spanish >= 2 else "English"


# ---------------------------------------------------------------------------
# Single LLM steps (also used as LangGraph nodes)
# ---------------------------------------------------------------------------
def route_question(question: str, history: str = NO_HISTORY, version: str = "few_shot"):
    """Classify the question. version = "zero_shot" | "few_shot" | "cot" (experiment E2).

    Returns (RouteDecision, llm_calls, used_fallback). The fallback is data_query because it
    is the most common type of question; confidence 0 marks that it was not a real decision.
    """
    default = RouteDecision(route="data_query", confidence=0.0)
    return invoke_structured(
        router_prompts[version], "router", RouteDecision,
        {"question": question, "history": history}, default,
    )


def generate_sql_query(question: str, history: str = NO_HISTORY,
                       previous_sql: str = "", previous_error: str = "", **llm_overrides):
    """Ask the SQL model for a query. previous_sql/previous_error are used by the retry loop.

    Returns (SQLQuery, llm_calls, used_fallback). The fallback has an empty SQL string, which
    the SQL tool rejects, so the retry loop handles it like any other failed query.
    """
    # The feedback goes at the END of the message (after the question), so it is the last
    # thing the model reads. A softer message placed before the question was ignored.
    feedback = ""
    if previous_error:
        feedback = (
            "\n\nYOUR PREVIOUS QUERY FAILED:\n"
            f"{previous_sql}\n"
            f"Error: {previous_error}\n"
            f"{error_hint(previous_error)}\n"
            "Do not repeat the same query. Look at the schema to see which table has each "
            "column, fix the error and write a corrected query."
        )
    default = SQLQuery(sql="", tables=[], explanation="The model output could not be parsed.")
    return invoke_structured(
        sql_prompt, "generate_sql", SQLQuery,
        {"question": question, "history": history, "previous_error": feedback},
        default, **llm_overrides,
    )


def write_answer(question: str, sql: str, result: dict) -> str:
    """Turn the SQL tool result into a plain-language answer (1 LLM call)."""
    chain = answer_prompt | get_llm("write_answer") | StrOutputParser()
    return chain.invoke({
        "question": question,
        "sql": sql or "(none)",
        "results": rows_to_text(result["rows"]) if result["ok"] else "(none)",
        "error": result["error"] or "none",
        "language": detect_language(question),
    })


def explain_concept(question: str, context: str) -> str:
    """Explain a business term using the retrieved glossary text (1 LLM call)."""
    chain = concept_prompt | get_llm("explain_concept") | StrOutputParser()
    return chain.invoke({"question": question, "context": context,
                         "language": detect_language(question)})


# ---------------------------------------------------------------------------
# R3: sequential chain. Each step adds one key to the dict and passes it on:
# {"question"} -> + "query" -> + "result" -> + "answer"
# ---------------------------------------------------------------------------
data_query_chain = (
    RunnablePassthrough.assign(query=lambda x: generate_sql_query(x["question"])[0])
    | RunnablePassthrough.assign(result=lambda x: run_sql(x["query"].sql))
    | RunnablePassthrough.assign(
        answer=lambda x: write_answer(x["question"], x["query"].sql, x["result"]))
)


# ---------------------------------------------------------------------------
# R4: parallel report
# ---------------------------------------------------------------------------
# Spanish -> English names, so filters also work for questions in Spanish.
CATEGORY_ALIASES = {
    "furniture": "Furniture", "muebles": "Furniture", "mobiliario": "Furniture",
    "office supplies": "Office Supplies", "artículos de oficina": "Office Supplies",
    "articulos de oficina": "Office Supplies", "suministros de oficina": "Office Supplies",
    "material de oficina": "Office Supplies", "útiles de oficina": "Office Supplies",
    "technology": "Technology", "tecnología": "Technology", "tecnologia": "Technology",
}
# Spanish "este" also means "this", so East needs a longer phrase in Spanish.
REGION_ALIASES = {
    "east": "East", "eastern": "East", "región este": "East", "region este": "East",
    "zona este": "East", "del este": "East", "el este": "East",
    "west": "West", "western": "West", "oeste": "West",
    "central": "Central", "centro": "Central",
    "south": "South", "southern": "South", "sur": "South",
}


def find_alias(text: str, aliases: dict) -> str | None:
    """Return the value of the first alias that appears in the text as a whole word."""
    text = text.lower()
    for alias, value in aliases.items():
        if re.search(rf"\b{re.escape(alias)}\b", text):
            return value
    return None


def extract_filters(question: str) -> dict:
    """Find an optional category and region in the question (no LLM, simple matching)."""
    return {
        "category": find_alias(question, CATEGORY_ALIASES),
        "region": find_alias(question, REGION_ALIASES),
    }


# Common FROM/JOIN part of the sales and profit queries. The WHERE uses "? IS NULL OR ..."
# so the same fixed query works with and without each filter
# (params: category, category, region, region).
ITEMS_FROM = """
FROM "order_items" oi
JOIN "orders" o ON oi."order_id" = o."order_id"
JOIN "products" p ON oi."product_key" = p."product_key"
WHERE (? IS NULL OR p."category" = ?) AND (? IS NULL OR o."region" = ?)
"""

SALES_SUMMARY_SQL = f"""
SELECT COUNT(DISTINCT o."order_id") AS num_orders,
       ROUND(SUM(oi."sales"), 2) AS total_sales,
       ROUND(SUM(oi."sales") / COUNT(DISTINCT o."order_id"), 2) AS avg_order_value,
       SUM(oi."quantity") AS units_sold
{ITEMS_FROM}"""

TOP_PRODUCTS_SQL = f"""
SELECT p."product_name", ROUND(SUM(oi."sales"), 2) AS total_sales
{ITEMS_FROM}
GROUP BY p."product_key", p."product_name" ORDER BY total_sales DESC LIMIT 5"""

# One row per ship mode. Orders (not order lines) are counted, so an order with a product of
# the category counts once.
SHIPMENTS_SQL = """
SELECT o."ship_mode",
       COUNT(*) AS num_orders,
       ROUND(AVG(julianday(o."ship_date") - julianday(o."order_date")), 1) AS avg_days_to_ship,
       MAX(julianday(o."ship_date") - julianday(o."order_date")) AS max_days_to_ship
FROM "orders" o
WHERE (? IS NULL OR o."order_id" IN (
          SELECT oi."order_id" FROM "order_items" oi
          JOIN "products" p ON oi."product_key" = p."product_key"
          WHERE p."category" = ?))
  AND (? IS NULL OR o."region" = ?)
GROUP BY o."ship_mode" ORDER BY num_orders DESC"""

PROFIT_SUMMARY_SQL = f"""
SELECT ROUND(SUM(oi."profit"), 2) AS total_profit,
       ROUND(100.0 * SUM(oi."profit") / SUM(oi."sales"), 1) AS profit_margin_pct,
       ROUND(100.0 * AVG(oi."discount"), 1) AS avg_discount_pct
{ITEMS_FROM}"""

PROFIT_BY_SUBCATEGORY_SQL = f"""
SELECT p."sub_category", ROUND(SUM(oi."profit"), 2) AS total_profit,
       ROUND(100.0 * SUM(oi."profit") / SUM(oi."sales"), 1) AS profit_margin_pct
{ITEMS_FROM}
GROUP BY p."sub_category" ORDER BY total_profit {{order}} LIMIT 3"""


def run_section(title: str, sql: str, params: tuple) -> str:
    """Run one fixed query and return its result as a titled text table."""
    result = run_sql(sql, params)
    body = rows_to_text(result["rows"]) if result["ok"] else f"(query failed: {result['error']})"
    return f"{title}:\n{body}"


def filter_params(filters: dict) -> tuple:
    """Parameters for the '? IS NULL OR ...' filters: category twice, region twice."""
    return (filters["category"], filters["category"], filters["region"], filters["region"])


def sales_branch(filters: dict) -> str:
    params = filter_params(filters)
    return "\n\n".join([
        run_section("Totals", SALES_SUMMARY_SQL, params),
        run_section("Top 5 products by sales", TOP_PRODUCTS_SQL, params),
    ])


def shipments_branch(filters: dict) -> str:
    return run_section("Orders per ship mode", SHIPMENTS_SQL, filter_params(filters))


def profit_branch(filters: dict) -> str:
    params = filter_params(filters)
    return "\n\n".join([
        run_section("Totals", PROFIT_SUMMARY_SQL, params),
        run_section("Most profitable sub-categories",
                    PROFIT_BY_SUBCATEGORY_SQL.format(order="DESC"), params),
        run_section("Least profitable sub-categories",
                    PROFIT_BY_SUBCATEGORY_SQL.format(order="ASC"), params),
    ])


# The three branches receive the same filters dict and run at the same time.
# Output: {"sales": "...", "shipments": "...", "profit": "..."}
report_branches = RunnableParallel(
    sales=sales_branch,
    shipments=shipments_branch,
    profit=profit_branch,
)


def describe_filters(filters: dict) -> str:
    parts = [f"{key} = {value}" for key, value in filters.items() if value]
    return ", ".join(parts) if parts else "none (whole business)"


def synthesize_report(question: str, filters: dict, tables: dict) -> str:
    """One LLM call that turns the three branch results into a report."""
    chain = report_prompt | get_llm("synthesize_report") | StrOutputParser()
    return chain.invoke({"question": question, "filters": describe_filters(filters),
                         "language": detect_language(question), **tables})


# {"question"} -> + "filters" -> + "tables" (3 parallel branches) -> + "report"
report_chain = (
    RunnablePassthrough.assign(filters=lambda x: extract_filters(x["question"]))
    | RunnablePassthrough.assign(tables=itemgetter("filters") | report_branches)
    | RunnablePassthrough.assign(
        report=lambda x: synthesize_report(x["question"], x["filters"], x["tables"]))
)


# ---------------------------------------------------------------------------
# Concept chain: retrieve glossary sections (RAG, R12), then explain the term.
# {"question"} -> + "context" -> + "answer"
# ---------------------------------------------------------------------------
concept_chain = (
    RunnablePassthrough.assign(context=lambda x: format_glossary(search_glossary(x["question"])))
    | RunnablePassthrough.assign(answer=lambda x: explain_concept(x["question"], x["context"]))
)


# ---------------------------------------------------------------------------
# R5: router chain. Adds "route", then RunnableBranch picks the first matching condition;
# the last chain (data_query_chain) is the default.
# ---------------------------------------------------------------------------
router_chain = (
    RunnablePassthrough.assign(route=lambda x: route_question(x["question"])[0].route)
    | RunnableBranch(
        (lambda x: x["route"] == "report", report_chain),
        (lambda x: x["route"] == "concept", concept_chain),
        data_query_chain,
    )
)
