"""Prompt templates for every LLM step (R1) and few-shot examples (R2).

Each template has a system message (role and rules), input variables in {braces} and
explicit output format instructions.

Fixed texts (database schema, few-shot examples, format instructions) are filled in with
.partial(). Values given that way are inserted as plain text, so the curly braces of the
JSON examples do not need to be escaped.
"""

import json

from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# Database schema shown to the SQL model (data/store.db, built by scripts/build_db.py).
# Identifiers are always quoted, as the SQL prompt asks the model to do.
# ---------------------------------------------------------------------------
SCHEMA_DESCRIPTION = """\
"customers"("customer_id" TEXT PK, "customer_name" TEXT, "segment" TEXT)
  segment values: Consumer, Corporate, Home Office
"products"("product_key" INTEGER PK, "product_id" TEXT, "product_name" TEXT, "category" TEXT,
  "sub_category" TEXT)
  category values: Furniture, Office Supplies, Technology
  sub_category values: Accessories, Appliances, Art, Binders, Bookcases, Chairs, Copiers,
  Envelopes, Fasteners, Furnishings, Labels, Machines, Paper, Phones, Storage, Supplies, Tables
"orders"("order_id" TEXT PK, "order_date" TEXT, "ship_date" TEXT, "ship_mode" TEXT,
  "customer_id" TEXT FK -> customers, "country" TEXT, "city" TEXT, "state" TEXT,
  "postal_code" TEXT, "region" TEXT)
  ship_mode values: Standard Class, Second Class, First Class, Same Day
  region values: Central, East, South, West
"order_items"("row_id" INTEGER PK, "order_id" TEXT FK -> orders,
  "product_key" INTEGER FK -> products, "sales" REAL, "quantity" INTEGER,
  "discount" REAL (0.2 = 20%), "profit" REAL)

Notes:
- One order has one or more rows in "order_items" (one per product).
- "sales" is the amount of the order line after discount (quantity and discount are already
  included): total sales = SUM("sales"). Do not multiply it by "quantity".
- "profit" can be negative (a loss). Profit margin = SUM("profit") / SUM("sales").
- Join "order_items" to "products" ONLY by "product_key". "product_id" is not unique
  (a few IDs are shared by two different products), so group products by "product_key"
  and "product_name".
- Dates are text 'YYYY-MM-DD'. Use strftime('%Y', "order_date") for the year and
  strftime('%Y-%m', "order_date") for the month. Orders go from 2014 to 2017.
  Days to ship = julianday("ship_date") - julianday("order_date").
- All orders are in the United States. The location of an order (city, state, region) is in
  "orders"; "customers" has no location columns.
- All data is in English. Translate words from Spanish questions (e.g. "muebles" ->
  'Furniture', "región oeste" -> 'West', "sillas" -> 'Chairs').
"""

# ---------------------------------------------------------------------------
# SQL few-shot examples (R2): question -> expected JSON answer.
# Every query below was run on the real database (see tests/test_chains.py).
# ---------------------------------------------------------------------------
SQL_EXAMPLES = [
    {
        "question": "¿Cuáles son los 5 productos más vendidos en la región oeste?",
        "sql": 'SELECT p."product_name", SUM(oi."quantity") AS units_sold '
               'FROM "order_items" oi '
               'JOIN "orders" o ON oi."order_id" = o."order_id" '
               'JOIN "products" p ON oi."product_key" = p."product_key" '
               "WHERE o.\"region\" = 'West' "
               'GROUP BY p."product_key", p."product_name" ORDER BY units_sold DESC LIMIT 5',
        "tables": ["order_items", "orders", "products"],
        "explanation": "Sums the units sold per product in orders of the West region "
                       "and keeps the 5 highest.",
    },
    {
        "question": "How many orders were shipped with each ship mode?",
        "sql": 'SELECT "ship_mode", COUNT(*) AS num_orders FROM "orders" '
               'GROUP BY "ship_mode" ORDER BY num_orders DESC',
        "tables": ["orders"],
        "explanation": "Counts the orders per ship mode.",
    },
    {
        "question": "Who are the top 5 customers by sales?",
        "sql": 'SELECT c."customer_name", ROUND(SUM(oi."sales"), 2) AS total_sales '
               'FROM "customers" c JOIN "orders" o ON c."customer_id" = o."customer_id" '
               'JOIN "order_items" oi ON o."order_id" = oi."order_id" '
               'GROUP BY c."customer_id", c."customer_name" ORDER BY total_sales DESC LIMIT 5',
        "tables": ["customers", "orders", "order_items"],
        "explanation": "Sums the sales of all order lines per customer and keeps the 5 highest.",
    },
    {
        "question": "Which sub-categories lost money in 2017?",
        "sql": 'SELECT p."sub_category", ROUND(SUM(oi."profit"), 2) AS total_profit '
               'FROM "order_items" oi '
               'JOIN "orders" o ON oi."order_id" = o."order_id" '
               'JOIN "products" p ON oi."product_key" = p."product_key" '
               "WHERE strftime('%Y', o.\"order_date\") = '2017' "
               'GROUP BY p."sub_category" HAVING total_profit < 0 ORDER BY total_profit',
        "tables": ["order_items", "orders", "products"],
        "explanation": "Sums the profit per sub-category for orders of 2017 and keeps the "
                       "negative ones.",
    },
    {
        "question": "¿Cuántos pedidos hubo por mes en 2016?",
        "sql": "SELECT strftime('%Y-%m', \"order_date\") AS month, COUNT(*) AS num_orders "
               "FROM \"orders\" WHERE strftime('%Y', \"order_date\") = '2016' "
               "GROUP BY month ORDER BY month",
        "tables": ["orders"],
        "explanation": "Counts the orders of each month of 2016.",
    },
]


def format_sql_examples(examples: list[dict]) -> str:
    """Turn the example list into text: 'Question: ...' followed by the JSON answer."""
    blocks = []
    for ex in examples:
        answer = {"sql": ex["sql"], "tables": ex["tables"], "explanation": ex["explanation"]}
        blocks.append(f"Question: {ex['question']}\nAnswer: {json.dumps(answer, ensure_ascii=False)}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# SQL prompt (R1, R2)
# Variables: question, history, previous_error, format_instructions
# ---------------------------------------------------------------------------
sql_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert SQLite analyst for Superstore, a US retailer of furniture, office "
     "supplies and technology products.\n"
     "Write ONE SQLite SELECT query that answers the user's question.\n\n"
     "Database schema:\n{schema}\n"
     "Rules:\n"
     "- Only SELECT statements. Never modify data.\n"
     "- Always wrap table and column names in double quotes, e.g. \"order_items\".\n"
     "- Use only the tables and columns listed in the schema.\n"
     "- Give columns readable aliases and round money values to 2 decimals.\n"
     "- Add ORDER BY when the question asks for a ranking, and LIMIT when it asks for a top N.\n\n"
     "Examples:\n{examples}\n\n"
     "Output format:\n{format_instructions}\n"
     "Answer with the JSON object only, no other text."),
    ("human",
     "Previous conversation (use it to understand follow-up questions):\n{history}\n\n"
     "Question: {question}"
     "{previous_error}"),
]).partial(schema=SCHEMA_DESCRIPTION, examples=format_sql_examples(SQL_EXAMPLES))


# ---------------------------------------------------------------------------
# Router prompts (R1, R2, R5). Three versions for experiment E2.
# Variables: question, history, format_instructions
# ---------------------------------------------------------------------------
ROUTER_SYSTEM = (
    "You are the router of a business assistant for Superstore, a US retailer of furniture, "
    "office supplies and technology products.\n"
    "Classify the user's question into exactly one route:\n"
    "- data_query: asks for a specific fact, number, list or ranking that can be answered "
    "with one database query (e.g. sales of a product, orders in a state, top 5 ...).\n"
    "- concept: asks what a business term means or how a metric is defined or calculated, "
    "without asking for actual numbers (e.g. 'What is the profit margin?').\n"
    "- report: asks for a broad overview, summary or report of the business or of one "
    "category/region, covering several areas (sales, shipments, profit).\n"
    "Words like report, summary, overview, resumen, informe or panorama mean report, even "
    "when the question names a category or a region.\n"
    "Only an incomplete follow-up like 'And for furniture?' keeps the route of the previous "
    "question. A complete new question is classified on its own.\n"
)

ROUTER_EXAMPLES = """\
Question: Which products were sold in California?
Answer: {"route": "data_query", "confidence": 0.95}

Question: What is the average order value?
Answer: {"route": "data_query", "confidence": 0.8}

Question: What does "average order value" mean?
Answer: {"route": "concept", "confidence": 0.95}

Question: ¿Qué significa margen de ganancia?
Answer: {"route": "concept", "confidence": 0.95}

Question: Give me a general report of how the business is doing.
Answer: {"route": "report", "confidence": 0.95}

Question: Hazme un resumen de la categoría tecnología: ventas, envíos y ganancias.
Answer: {"route": "report", "confidence": 0.9}

Question: Overview of furniture in the West region.
Answer: {"route": "report", "confidence": 0.9}

Question: ¿Cuántos pedidos se enviaron con Same Day en 2017?
Answer: {"route": "data_query", "confidence": 0.95}
"""

ROUTER_HUMAN = (
    "Previous conversation:\n{history}\n\n"
    "Question: {question}"
)

# Zero-shot: only the route descriptions, no examples.
router_prompt_zero_shot = ChatPromptTemplate.from_messages([
    ("system",
     ROUTER_SYSTEM
     + "\nOutput format:\n{format_instructions}\n"
       "Answer with the JSON object only, no other text."),
    ("human", ROUTER_HUMAN),
])

# Few-shot: route descriptions + labeled examples (default version).
router_prompt_few_shot = ChatPromptTemplate.from_messages([
    ("system",
     ROUTER_SYSTEM
     + "\nExamples:\n{examples}\n"
       "Output format:\n{format_instructions}\n"
       "Answer with the JSON object only, no other text."),
    ("human", ROUTER_HUMAN),
]).partial(examples=ROUTER_EXAMPLES)

# Chain-of-thought: the model first writes its reasoning in a "reasoning" field, then the
# route. RouteDecision ignores extra fields, so the same parser still works.
router_prompt_cot = ChatPromptTemplate.from_messages([
    ("system",
     ROUTER_SYSTEM
     + "\nThink step by step before deciding:\n"
       "1. Does the question ask for actual numbers or lists from the data?\n"
       "2. Or does it only ask what a term means or how it is calculated?\n"
       "3. Or does it ask for a broad overview of several areas?\n\n"
       "Output format: a JSON object with these keys, in this order:\n"
       '{{"reasoning": "<one or two sentences>", '
       '"route": "data_query" | "concept" | "report", "confidence": <number from 0 to 1>}}\n'
       "{format_instructions}\n"
       "Answer with the JSON object only, no other text."),
    ("human", ROUTER_HUMAN),
])

router_prompts = {
    "zero_shot": router_prompt_zero_shot,
    "few_shot": router_prompt_few_shot,
    "cot": router_prompt_cot,
}
router_prompt = router_prompt_few_shot  # version used by the agent


# ---------------------------------------------------------------------------
# Answer prompt: turns the SQL result rows into a plain-language answer.
# Variables: question, sql, results, error, language
# ---------------------------------------------------------------------------
answer_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a business assistant for Superstore, a US retailer of furniture, office "
     "supplies and technology products.\n"
     "You receive a user's question, the SQL query that was run and its result rows.\n"
     "Rules:\n"
     "- Answer in the language requested at the end of the message.\n"
     "- Use ONLY the numbers and names in the result rows. Never invent data.\n"
     "- If the result is empty, say that no data matched the question.\n"
     "- If there is an error instead of results, say politely that the question could not "
     "be answered and suggest rephrasing it. Do not show the raw error.\n\n"
     "Output format:\n"
     "- First, one or two sentences that answer the question directly.\n"
     "- Then, if there are several rows, a short bullet list (at most 10 bullets).\n"
     "- Format money with 2 decimals. No SQL in the answer."),
    ("human",
     "Question: {question}\n\n"
     "SQL query:\n{sql}\n\n"
     "Result rows:\n{results}\n\n"
     "Error: {error}\n\n"
     "Write your answer in {language}."),
])


# ---------------------------------------------------------------------------
# Concept prompt: explains a business term using the retrieved glossary text (RAG).
# Variables: question, context, language
# ---------------------------------------------------------------------------
concept_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a business assistant for Superstore, a US retailer of furniture, office "
     "supplies and technology products.\n"
     "Explain the business term the user asks about, using ONLY the glossary text below.\n"
     "If the glossary does not cover the term, say so instead of guessing.\n"
     "Keep table and column names exactly as written in the glossary, in English "
     "(e.g. \"orders\", \"ship_mode\"), even when answering in Spanish.\n"
     "Answer in the language requested at the end of the message.\n\n"
     "Glossary text:\n{context}\n\n"
     "Output format:\n"
     "- One sentence with the definition.\n"
     "- One sentence on how it is calculated or which table/column it comes from, if the "
     "glossary says so.\n"
     "- One short example of a question the user could ask about it."),
    ("human",
     "Question: {question}\n\n"
     "Write your answer in {language}."),
])


# ---------------------------------------------------------------------------
# Report prompt: synthesizes the three parallel branches into one report (R4).
# Variables: question, filters, sales, shipments, profit, language
# ---------------------------------------------------------------------------
report_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a business analyst for Superstore, a US retailer of furniture, office supplies "
     "and technology products.\n"
     "You receive three result tables computed from the database: sales, shipments and "
     "profit. Write a short business report for a manager.\n"
     "Rules:\n"
     "- Answer in the language requested at the end of the message.\n"
     "- Use ONLY the numbers in the tables. Never invent data.\n"
     "- Copy each number exactly, together with the name of its row (product, ship mode or "
     "sub-category). The tables cover all years together: do not mention any year.\n"
     "- A negative profit is a loss: say so.\n"
     "- Mention the filters that were applied (category, region), if any.\n\n"
     "Output format (markdown):\n"
     "## Sales\n2-3 bullets\n"
     "## Shipments\n2-3 bullets\n"
     "## Profit\n2-3 bullets\n"
     "## Key takeaway\nOne sentence with the most important point for the manager."),
    ("human",
     "Question: {question}\n"
     "Filters applied: {filters}\n\n"
     "SALES:\n{sales}\n\n"
     "SHIPMENTS:\n{shipments}\n\n"
     "PROFIT:\n{profit}\n\n"
     "Write your answer in {language}."),
])
