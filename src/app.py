"""Streamlit chat UI for the Superstore assistant (R13), and CLI entry point.

Usage (from the project root, with Ollama running):
    streamlit run src/app.py                          # web UI
    python src/app.py --question "..." [--trace]      # CLI, same as python src/graph.py
"""

import time
import uuid

import pandas as pd
import streamlit as st
from streamlit import runtime

import graph
from config import MAX_SQL_ATTEMPTS

EXAMPLE_QUESTIONS = [
    "Which products were sold most in California?",
    "¿Cuáles son los 5 clientes que más han comprado?",
    "What does profit margin mean?",
    "Dame un resumen de muebles en la región oeste",
]


@st.cache_resource
def load_graph():
    """Build the graph once. All browser sessions share it; each one has its own thread_id,
    so the MemorySaver keeps their conversations apart."""
    return graph.build_graph()


def show_details(turn: dict) -> None:
    """Show how the agent got the answer: route, SQL, rows, glossary text or report tables."""
    with st.expander(f"Details — route: {turn['route']}, {turn['latency_s']} s, "
                     f"{turn['llm_calls']} LLM calls"):
        if turn["route"] == "data_query":
            st.write(f"SQL attempts: {turn['attempts']} of {MAX_SQL_ATTEMPTS}")
            if turn["sql"]:
                st.code(turn["sql"], language="sql")
            if turn["sql_error"]:
                st.warning(f"Last SQL error: {turn['sql_error']}")
            if turn["results"]:
                st.dataframe(pd.DataFrame(turn["results"]), hide_index=True)
        elif turn["route"] == "concept":
            st.markdown("**Glossary entries used:**")
            st.text(turn["context"] or "")
        elif turn["route"] == "report":
            st.write(f"Filters found in the question: {turn['filters']}")
            for name, table in (turn["report_tables"] or {}).items():
                st.markdown(f"**{name}**")
                st.text(table)


def run_question(question: str) -> dict:
    """Ask the agent and keep only what the UI needs to show this turn again later."""
    start = time.perf_counter()
    state = graph.ask(load_graph(), question, st.session_state.thread_id)
    keys = ["answer", "route", "sql", "sql_error", "attempts", "results", "context",
            "filters", "report_tables", "llm_calls"]
    turn = {key: state.get(key) for key in keys}
    turn["latency_s"] = round(time.perf_counter() - start, 1)
    return turn


def main_ui():
    st.set_page_config(page_title="Ask Your Store Data", page_icon="🛒")
    st.title("Ask Your Store Data")
    st.caption("Questions in English or Spanish about the Superstore database. "
               "Local open-weight models via Ollama.")

    # One thread_id per browser session = one conversation memory.
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.turns = []  # list of (question, turn) for display

    with st.sidebar:
        st.header("Try a question")
        clicked = None
        for example in EXAMPLE_QUESTIONS:
            if st.button(example, width="stretch"):
                clicked = example
        st.divider()
        if st.button("New conversation", width="stretch"):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.turns = []
            st.rerun()
        st.caption(f"Thread: {st.session_state.thread_id[:8]}")

    # Show the conversation so far.
    for question, turn in st.session_state.turns:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.markdown(turn["answer"] or "")
            show_details(turn)

    question = st.chat_input("Ask about products, orders, customers...") or clicked
    if not question:
        return

    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking... (on CPU this can take 20-60 seconds)"):
            try:
                turn = run_question(question)
            except Exception as error:  # e.g. Ollama is not running
                st.error(f"The agent failed: {error}. Is Ollama running (`ollama serve`)?")
                return
        st.markdown(turn["answer"] or "")
        show_details(turn)
    st.session_state.turns.append((question, turn))


if __name__ == "__main__":
    if runtime.exists():  # started with `streamlit run`
        main_ui()
    else:                 # started with `python src/app.py`
        graph.main()
