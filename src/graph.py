"""LangGraph agent: state, nodes and edges (R5, R6, R7).

START -> router -+- data_query -> generate_sql -> execute_sql -> check_sql -+- ok -> write_answer -> END
                 |                     ^                                    |
                 |                     +---- error and attempts < max ------+
                 |                                                          +- attempts == max -> write_answer
                 +- concept -> retrieve_glossary -> explain_concept -> END
                 +- report  -> parallel_report -> synthesize_report -> END

Usage:
    python src/graph.py --question "Which products were sold most in California?"
    python src/graph.py --question "..." --trace     # print every node and its state changes
    python src/graph.py                              # interactive chat (memory between turns)
"""

import argparse
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import chains
from config import MAX_SQL_ATTEMPTS
from tools import format_glossary, run_sql, search_glossary


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # conversation memory (add_messages appends)
    question: str
    route: str                 # "data_query" | "concept" | "report"
    sql: str | None
    sql_error: str | None
    attempts: int              # SQL retry counter
    results: list[dict] | None  # rows of the last query that ran (None = it failed)
    context: str | None        # retrieved glossary text
    filters: dict | None       # report filters: {"category": ..., "region": ...}
    report_tables: dict | None  # results of the 3 parallel report branches
    answer: str | None
    llm_calls: int             # for experiment E3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
HISTORY_MESSAGES = 6     # how many previous messages are shown to the router and SQL prompts
HISTORY_CHARS = 300      # long answers (e.g. reports) are cut to keep the prompt small


def format_history(messages: list) -> str:
    """Turn the last messages into 'User: ... / Assistant: ...' lines for the prompts."""
    lines = []
    for msg in messages[-HISTORY_MESSAGES:]:
        role = "User" if msg.type == "human" else "Assistant"
        text = msg.content if len(msg.content) <= HISTORY_CHARS else msg.content[:HISTORY_CHARS] + "..."
        lines.append(f"{role}: {text}")
    return "\n".join(lines) or chains.NO_HISTORY


def previous_messages(state: AgentState) -> list:
    """All messages except the last one, which is the current question."""
    return state["messages"][:-1]


EMPTY_RESULT_ERROR = (
    "The query ran but returned no rows (or only NULL values). Check that filter values "
    "match the data: English names (e.g. 'Furniture', 'West') and dates like 'YYYY-MM-DD'."
)


def looks_empty(rows: list[dict]) -> bool:
    """An 'obviously wrong' result: no rows, or one row where every value is NULL
    (e.g. SUM over no matching rows)."""
    if not rows:
        return True
    return len(rows) == 1 and all(value is None for value in rows[0].values())


# ---------------------------------------------------------------------------
# Nodes. Each node receives the full state and returns only the keys it changes.
# ---------------------------------------------------------------------------
def router_node(state: AgentState) -> dict:
    history = format_history(previous_messages(state))
    decision, calls, _ = chains.route_question(state["question"], history)
    return {"route": decision.route, "llm_calls": state["llm_calls"] + calls}


def generate_sql_node(state: AgentState) -> dict:
    # On a retry, the previous query and its error are sent back to the model (R7).
    query, calls, _ = chains.generate_sql_query(
        state["question"],
        history=format_history(previous_messages(state)),
        previous_sql=state["sql"] or "",
        previous_error=state["sql_error"] or "",
    )
    return {
        "sql": query.sql,
        "attempts": state["attempts"] + 1,
        "llm_calls": state["llm_calls"] + calls,
    }


def execute_sql_node(state: AgentState) -> dict:
    result = run_sql(state["sql"])
    if not result["ok"]:
        return {"results": None, "sql_error": result["error"]}
    if looks_empty(result["rows"]):
        # The query is valid, so keep the rows; but mark it so check_sql retries.
        return {"results": result["rows"], "sql_error": EMPTY_RESULT_ERROR}
    return {"results": result["rows"], "sql_error": None}


def write_answer_node(state: AgentState) -> dict:
    if state["results"] is not None:
        # The query ran (possibly with no rows after all attempts): answer from the rows.
        result = {"ok": True, "rows": state["results"], "error": None}
    else:
        # Every attempt failed: the prompt asks the model to explain it politely.
        result = {"ok": False, "rows": [], "error": state["sql_error"]}
    answer = chains.write_answer(state["question"], state["sql"], result)
    return {"answer": answer, "messages": [AIMessage(answer)],
            "llm_calls": state["llm_calls"] + 1}


def retrieve_glossary_node(state: AgentState) -> dict:
    # RAG (R12): the most relevant sections of data/glossary.md. No LLM call (only embeddings).
    documents = search_glossary(state["question"])
    return {"context": format_glossary(documents)}


def explain_concept_node(state: AgentState) -> dict:
    answer = chains.explain_concept(state["question"], state["context"])
    return {"answer": answer, "messages": [AIMessage(answer)],
            "llm_calls": state["llm_calls"] + 1}


def parallel_report_node(state: AgentState) -> dict:
    # No LLM here: three fixed SQL queries run in parallel (RunnableParallel, R4).
    filters = chains.extract_filters(state["question"])
    tables = chains.report_branches.invoke(filters)
    return {"filters": filters, "report_tables": tables}


def synthesize_report_node(state: AgentState) -> dict:
    answer = chains.synthesize_report(state["question"], state["filters"], state["report_tables"])
    return {"answer": answer, "messages": [AIMessage(answer)],
            "llm_calls": state["llm_calls"] + 1}


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------
def route_after_router(state: AgentState) -> str:
    return state["route"]


def build_graph(max_attempts: int = MAX_SQL_ATTEMPTS, checkpointer=None):
    """Build and compile the agent.

    max_attempts: SQL attempts before giving up (3 = retry loop on, 1 = off, experiment E3).
    checkpointer: MemorySaver keeps the state of each thread_id between questions (R6).
    """

    def check_sql(state: AgentState) -> str:
        """Decide what to do after running the SQL (R7)."""
        if state["sql_error"] is None:
            return "ok"
        if state["attempts"] < max_attempts:
            return "retry"
        return "give_up"

    builder = StateGraph(AgentState)
    builder.add_node("router", router_node)
    builder.add_node("generate_sql", generate_sql_node)
    builder.add_node("execute_sql", execute_sql_node)
    builder.add_node("write_answer", write_answer_node)
    builder.add_node("retrieve_glossary", retrieve_glossary_node)
    builder.add_node("explain_concept", explain_concept_node)
    builder.add_node("parallel_report", parallel_report_node)
    builder.add_node("synthesize_report", synthesize_report_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_after_router, {
        "data_query": "generate_sql",
        "concept": "retrieve_glossary",
        "report": "parallel_report",
    })
    # data_query path with the retry loop
    builder.add_edge("generate_sql", "execute_sql")
    builder.add_conditional_edges("execute_sql", check_sql, {
        "ok": "write_answer",
        "retry": "generate_sql",
        "give_up": "write_answer",
    })
    builder.add_edge("write_answer", END)
    # concept path
    builder.add_edge("retrieve_glossary", "explain_concept")
    builder.add_edge("explain_concept", END)
    # report path
    builder.add_edge("parallel_report", "synthesize_report")
    builder.add_edge("synthesize_report", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


# ---------------------------------------------------------------------------
# Running the agent
# ---------------------------------------------------------------------------
def new_turn(question: str) -> dict:
    """Input for one question. The checkpointer keeps the state of the thread between
    questions, so every per-question field is reset here; only `messages` accumulates."""
    return {
        "messages": [HumanMessage(question)],
        "question": question,
        "route": "",
        "sql": None,
        "sql_error": None,
        "attempts": 0,
        "results": None,
        "context": None,
        "filters": None,
        "report_tables": None,
        "answer": None,
        "llm_calls": 0,
    }


def short(value, limit: int = 200) -> str:
    """Shorten a state value for the trace output."""
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return f"{len(value)} rows, first: {value[0]}"
    if isinstance(value, list) and value and hasattr(value[-1], "content"):
        value = f"{value[-1].type}: {value[-1].content}"
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


def ask(graph, question: str, thread_id: str, trace: bool = False) -> dict:
    """Run one question in a conversation thread and return the final state."""
    config = {"configurable": {"thread_id": thread_id}}
    if not trace:
        return graph.invoke(new_turn(question), config)
    # stream_mode="updates" yields {node_name: {changed keys}} after every node.
    for step in graph.stream(new_turn(question), config, stream_mode="updates"):
        for node, changes in step.items():
            print(f"\n--- node: {node}")
            for key, value in (changes or {}).items():
                print(f"    {key}: {short(value)}")
    return graph.get_state(config).values


def main():
    parser = argparse.ArgumentParser(description="Ask the Superstore assistant a question.")
    parser.add_argument("--question", help="question to ask; without it, start a chat")
    parser.add_argument("--trace", action="store_true", help="print every node and its state changes")
    args = parser.parse_args()

    graph = build_graph()
    thread_id = str(uuid.uuid4())  # one thread per session = one conversation memory

    if args.question:
        state = ask(graph, args.question, thread_id, args.trace)
        print(f"\n{state['answer']}")
        print(f"\n[route={state['route']} attempts={state['attempts']} llm_calls={state['llm_calls']}]")
        return

    print("Ask a question about Superstore (empty line to quit).")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            break
        state = ask(graph, question, thread_id, args.trace)
        print(f"\nAssistant: {state['answer']}")
        print(f"[route={state['route']} attempts={state['attempts']} llm_calls={state['llm_calls']}]")


if __name__ == "__main__":
    main()
