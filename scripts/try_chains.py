"""Manual smoke test of the prompts and chains with the real Ollama models (step 2).

Usage (from the project root, with Ollama running):
    python scripts/try_chains.py            # run every part
    python scripts/try_chains.py router     # run only one part: router | sql | report | concept
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from chains import (  # noqa: E402
    concept_chain, data_query_chain, report_chain, route_question, rows_to_text,
)

ROUTER_QUESTIONS = [
    ("Which products were sold in Texas?", "data_query"),
    ("¿Cuál es el valor promedio de los pedidos en 2016?", "data_query"),
    ("What does 'ship mode' mean?", "concept"),
    ("¿Qué es el segmento de un cliente?", "concept"),
    ("Give me a report on the technology category.", "report"),
    ("Hazme un resumen general del negocio.", "report"),
]

SQL_QUESTIONS = [
    "Which products were sold in Texas?",
    "¿Cuáles son las 3 ciudades con más pedidos?",
]

REPORT_QUESTION = "Give me a report on furniture in the West region."

CONCEPT_QUESTIONS = [
    "What does profit margin mean?",
    "¿Qué es el ticket promedio?",
    "What is customer churn?",  # not in the glossary: the answer must say so
]


def try_router():
    print("\n=== ROUTER (3 prompt versions) ===")
    for version in ("zero_shot", "few_shot", "cot"):
        correct, start = 0, time.time()
        for question, expected in ROUTER_QUESTIONS:
            decision, calls, fallback = route_question(question, version=version)
            ok = decision.route == expected
            correct += ok
            print(f"  [{version}] {'OK  ' if ok else 'FAIL'} {decision.route:<10} "
                  f"conf={decision.confidence:.2f} calls={calls} fallback={fallback} | {question}")
        print(f"  -> {version}: {correct}/{len(ROUTER_QUESTIONS)} correct, "
              f"{(time.time() - start) / len(ROUTER_QUESTIONS):.1f} s per question\n")


def try_sql():
    print("\n=== SEQUENTIAL CHAIN: question -> SQL -> rows -> answer ===")
    for question in SQL_QUESTIONS:
        start = time.time()
        out = data_query_chain.invoke({"question": question})
        print(f"\nQuestion: {question}")
        print(f"SQL: {out['query'].sql}")
        print(f"Tables: {out['query'].tables} | Explanation: {out['query'].explanation}")
        if out["result"]["ok"]:
            print(f"Rows ({len(out['result']['rows'])}):\n{rows_to_text(out['result']['rows'], 5)}")
        else:
            print(f"SQL error: {out['result']['error']}")
        print(f"Answer:\n{out['answer']}")
        print(f"({time.time() - start:.1f} s)")


def try_report():
    print("\n=== PARALLEL REPORT ===")
    start = time.time()
    out = report_chain.invoke({"question": REPORT_QUESTION})
    print(f"Question: {REPORT_QUESTION}\nFilters: {out['filters']}\n")
    print(out["report"])
    print(f"({time.time() - start:.1f} s)")


def try_concept():
    print("\n=== CONCEPT (glossary RAG) ===")
    for question in CONCEPT_QUESTIONS:
        start = time.time()
        out = concept_chain.invoke({"question": question})
        titles = [line[4:] for line in out["context"].splitlines() if line.startswith("### ")]
        print(f"\nQuestion: {question}\nRetrieved: {titles}\n{out['answer']}")
        print(f"({time.time() - start:.1f} s)")


if __name__ == "__main__":
    parts = {"router": try_router, "sql": try_sql, "report": try_report, "concept": try_concept}
    selected = sys.argv[1:] or list(parts)
    for name in selected:
        parts[name]()
