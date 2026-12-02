"""Tools used by the agent: the SQL tool (R8) and the glossary retriever (RAG, R12).

Safety rules of the SQL tool:
- The database is opened in read-only mode, so even a bad query cannot change data.
- Only a single SELECT statement (optionally starting with WITH) is accepted.
- If the query has no LIMIT, "LIMIT 50" is added.
- The function never raises: it always returns {"ok": bool, "rows": [...], "error": str | None}.
"""

import re
import sqlite3

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from config import DB_PATH, EMBEDDING_MODEL, GLOSSARY_K, GLOSSARY_PATH, SQL_DEFAULT_LIMIT


def check_select(sql: str) -> str | None:
    """Return an error message if the query is not a single SELECT, otherwise None."""
    query = sql.strip().rstrip(";").strip()
    if not query:
        return "The query is empty."
    # A ";" left in the middle means there is more than one statement.
    if ";" in query:
        return "Only one SQL statement is allowed."
    first_word = query.split()[0].upper()
    if first_word not in ("SELECT", "WITH"):
        return f"Only SELECT queries are allowed, got '{first_word}'."
    return None


def add_limit(sql: str, limit: int = SQL_DEFAULT_LIMIT) -> str:
    """Add 'LIMIT n' at the end of the query if it does not already have a LIMIT."""
    query = sql.strip().rstrip(";").strip()
    if re.search(r"\bLIMIT\b", query, flags=re.IGNORECASE):
        return query
    return f"{query} LIMIT {limit}"


def run_sql(sql: str, params: tuple = ()) -> dict:
    """Run a read-only SELECT on the store database (data/store.db).

    params: optional values for the "?" placeholders of the query (used by the fixed
    report queries, so filter values are never pasted into the SQL text).

    Returns {"ok": True, "rows": [dict, ...], "error": None} on success, or
    {"ok": False, "rows": [], "error": "message"} on any problem.
    """
    error = check_select(sql)
    if error:
        return {"ok": False, "rows": [], "error": error}

    if not DB_PATH.exists():
        return {"ok": False, "rows": [],
                "error": f"Database not found at {DB_PATH}. Run scripts/download_data.sh and scripts/build_db.py."}

    query = add_limit(sql)
    conn = None
    try:
        # mode=ro opens the file read-only: INSERT/UPDATE/DELETE/DROP would fail.
        conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
        # By default SQLite turns an unknown "double-quoted" name into a text literal:
        # SELECT "region" FROM "products" returns the word 'region' instead of an error.
        # Turning that off makes a wrong column name fail, so the retry loop can fix it.
        # (setconfig exists from Python 3.12; on older versions this step is skipped.)
        if hasattr(conn, "setconfig"):
            conn.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
        conn.row_factory = sqlite3.Row  # rows behave like dicts (column name -> value)
        rows = [dict(row) for row in conn.execute(query, params).fetchall()]
        return {"ok": True, "rows": rows, "error": None}
    except sqlite3.Error as exc:
        # The error text is sent back to the SQL generator in the retry loop (R7).
        return {"ok": False, "rows": [], "error": str(exc)}
    finally:
        if conn is not None:
            conn.close()


def error_hint(error: str) -> str:
    """Give the SQL model a concrete hint for the two most common errors.

    Without it, qwen2.5-coder repeated the same wrong query in every retry
    (see docs/failure_case.md). The hint is computed from the real database schema.
    """
    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        tables = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name != 'sqlite_sequence'")]

        # "no such column: c.region" -> find the tables that do have a "region" column.
        match = re.search(r"no such column: (?:\w+\.)?\"?(\w+)\"?", error)
        if match:
            column = match.group(1)
            found = [t for t in tables
                     if column.lower() in (row[1].lower() for row in
                                           conn.execute(f'PRAGMA table_info("{t}")'))]
            if found:
                names = ", ".join(f'"{t}"' for t in found)
                return (f'Hint: the column "{column}" exists only in these tables: {names}. '
                        "Join the table that fits the question.")
            return f'Hint: no table has a column called "{column}". Use a column from the schema.'

        if "no such table" in error:
            return "Hint: the tables are: " + ", ".join(f'"{t}"' for t in tables) + "."
        return ""
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Glossary retriever (RAG, R12)
#
# 1. data/glossary.md is split into one chunk per "## " section (one business term or table).
# 2. Each chunk is turned into a vector with nomic-embed-text (Ollama) and stored in Chroma.
# 3. Search is hybrid:
#    a) keyword match: sections whose title or "Also called" names appear in the question
#       come first. nomic-embed-text is trained mostly on English, so Spanish questions
#       ("¿Qué son los ingresos?") were often matched to the wrong section by vectors alone;
#       the Spanish names in "Also called" fix that.
#    b) vector search fills the remaining places, for questions worded in other ways.
#
# The store lives in memory and is built the first time it is needed (33 chunks, a few
# seconds). Building it on start means it can never be out of date with glossary.md.
# ---------------------------------------------------------------------------
def load_glossary_sections(path=GLOSSARY_PATH) -> list[Document]:
    """Split glossary.md into one Document per '## ' section.

    metadata: "title" = the heading, "names" = title + "Also called" names, joined by "|"
    (Chroma metadata must be plain strings, not lists).
    """
    text = path.read_text(encoding="utf-8")
    documents = []
    for block in text.split("\n## ")[1:]:  # [0] is the file title and intro
        title, _, body = block.partition("\n")
        title = title.strip()
        names = [title]
        match = re.search(r"^Also called: (.+?)\.?$", body, flags=re.MULTILINE)
        if match:
            names += [name.strip() for name in match.group(1).split(",")]
        documents.append(Document(
            page_content=f"{title}\n{body.strip()}",
            metadata={"title": title, "names": "|".join(names)},
        ))
    return documents


def keyword_matches(question: str, documents: list[Document]) -> list[Document]:
    """Sections whose title or synonyms appear in the question as whole words.

    The longest matching name goes first: "revenue per category" is more specific than
    "revenue", so that section is ranked higher.
    """
    text = question.lower()
    scored = []
    for doc in documents:
        lengths = [len(name) for name in doc.metadata["names"].split("|")
                   if re.search(rf"\b{re.escape(name.lower())}\b", text)]
        if lengths:
            scored.append((max(lengths), doc))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored]


_glossary_documents = None
_glossary_store = None  # built once, then reused by every question


def get_glossary_store() -> Chroma:
    global _glossary_documents, _glossary_store
    if _glossary_store is None:
        _glossary_documents = load_glossary_sections()
        _glossary_store = Chroma.from_documents(
            _glossary_documents,
            embedding=OllamaEmbeddings(model=EMBEDDING_MODEL),
            collection_name="glossary",
            ids=[doc.metadata["title"] for doc in _glossary_documents],  # same id = no duplicates
        )
    return _glossary_store


def search_glossary(question: str, k: int = GLOSSARY_K) -> list[Document]:
    """Return the k most relevant glossary sections: keyword matches first, then vectors."""
    store = get_glossary_store()
    results = keyword_matches(question, _glossary_documents)
    for doc in store.similarity_search(question, k=k):
        if doc.metadata["title"] not in [d.metadata["title"] for d in results]:
            results.append(doc)
    return results[:k]


def format_glossary(documents: list[Document]) -> str:
    """Join the retrieved sections into the {context} text of the concept prompt."""
    return "\n\n".join(f"### {doc.page_content}" for doc in documents)


if __name__ == "__main__":
    # Quick manual test: python src/tools.py
    result = run_sql('SELECT ProductName, UnitPrice FROM "Products" ORDER BY UnitPrice DESC LIMIT 5')
    print(result)
