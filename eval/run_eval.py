"""Run the full agent on eval/test_cases.json and save one CSV row per case.

Usage (from the project root, with Ollama running):
    python eval/run_eval.py                       # all cases, retry loop on (3 attempts)
    python eval/run_eval.py --route data_query    # only one route
    python eval/run_eval.py --ids dq01 co02       # only some cases
    python eval/run_eval.py --max-attempts 1      # retry loop off (experiment E3)

Grading:
- data_query: the rows of the agent's SQL are compared with the rows of expected_sql.
  Every column of the expected result must appear (same values) as some column of the
  agent's result; extra columns are allowed, extra or missing rows are not. Numbers are
  rounded to 2 decimals. Order matters only when the case has "ordered": true.
- concept / report: the route must be right and every keyword group must appear in the
  answer (a group is a list of alternatives, e.g. ["Sales", "Ventas"]). For reports, the
  category/country filters found in the question must also be right.
"""

import argparse
import csv
import json
import sys
import time
import uuid
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "src"))
from config import MAX_SQL_ATTEMPTS  # noqa: E402
from graph import ask, build_graph  # noqa: E402
from tools import run_sql  # noqa: E402

CASES_PATH = EVAL_DIR / "test_cases.json"
RESULTS_DIR = EVAL_DIR / "results"

CSV_COLUMNS = ["id", "question", "expected_route", "predicted_route", "route_correct",
               "correct", "latency_s", "llm_calls", "attempts", "sql", "notes", "answer"]


def load_cases(route=None, ids=None) -> list[dict]:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if route:
        cases = [c for c in cases if c["expected_route"] == route]
    if ids:
        cases = [c for c in cases if c["id"] in ids]
    return cases


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------
def normalize(value):
    """Make values comparable: numbers rounded to 2 decimals, text without spaces at the ends."""
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    if isinstance(value, str):
        return value.strip()
    return value


def columns_of(rows: list[dict], ordered: bool) -> list[list]:
    """Turn rows into a list of columns (each column = list of normalized values)."""
    if not rows:
        return []
    columns = []
    for name in rows[0].keys():
        values = [normalize(row[name]) for row in rows]
        if not ordered:
            values = sorted(values, key=lambda v: (v is None, str(v)))
        columns.append(values)
    return columns


def rows_match(expected_rows: list[dict], predicted_rows: list[dict] | None, ordered: bool) -> bool:
    if predicted_rows is None or len(predicted_rows) != len(expected_rows):
        return False
    predicted_columns = columns_of(predicted_rows, ordered)
    return all(col in predicted_columns for col in columns_of(expected_rows, ordered))


def missing_keywords(text: str, groups: list[list[str]]) -> list[list[str]]:
    """Return the keyword groups with no alternative found in the text (case-insensitive)."""
    text = (text or "").lower()
    return [group for group in groups if not any(word.lower() in text for word in group)]


def grade(case: dict, state: dict) -> tuple[bool, str]:
    """Return (correct, notes) for one case and the final agent state."""
    if state["route"] != case["expected_route"]:
        return False, f"wrong route: {state['route']}"

    if case["expected_route"] == "data_query":
        expected = run_sql(case["expected_sql"])
        if not expected["ok"]:
            return False, f"expected_sql failed: {expected['error']}"
        if rows_match(expected["rows"], state["results"], case.get("ordered", False)):
            return True, ""
        got = "no rows (query failed)" if state["results"] is None else f"{len(state['results'])} rows"
        return False, f"rows differ: expected {len(expected['rows'])} rows, got {got}"

    criteria = case["criteria"]
    notes = []
    if "filters" in criteria and state["filters"] != criteria["filters"]:
        notes.append(f"wrong filters: {state['filters']}")
    missing = missing_keywords(state["answer"], criteria["keywords"])
    if missing:
        notes.append(f"missing keywords: {missing}")
    return not notes, "; ".join(notes)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def run_case(graph, case: dict) -> dict:
    """Ask one question in a new conversation thread, time it and grade it."""
    start = time.perf_counter()
    state = ask(graph, case["question"], thread_id=str(uuid.uuid4()))
    latency = time.perf_counter() - start
    correct, notes = grade(case, state)
    return {
        "id": case["id"],
        "question": case["question"],
        "expected_route": case["expected_route"],
        "predicted_route": state["route"],
        "route_correct": state["route"] == case["expected_route"],
        "correct": correct,
        "latency_s": round(latency, 1),
        "llm_calls": state["llm_calls"],
        "attempts": state["attempts"],
        "sql": state["sql"] or "",
        "notes": notes,
        "answer": state["answer"] or "",
    }


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict]) -> None:
    print(f"\n{'route':<12}{'cases':>6}{'route ok':>10}{'correct':>9}{'avg s':>8}{'avg calls':>11}")
    for route in ["data_query", "concept", "report", "all"]:
        group = [r for r in rows if route == "all" or r["expected_route"] == route]
        if not group:
            continue
        n = len(group)
        print(f"{route:<12}{n:>6}"
              f"{sum(r['route_correct'] for r in group):>7}/{n:<2}"
              f"{sum(r['correct'] for r in group):>6}/{n:<2}"
              f"{sum(r['latency_s'] for r in group) / n:>8.1f}"
              f"{sum(r['llm_calls'] for r in group) / n:>11.1f}")


def run_eval(cases: list[dict], max_attempts: int) -> list[dict]:
    graph = build_graph(max_attempts=max_attempts)
    rows = []
    for i, case in enumerate(cases, start=1):
        row = run_case(graph, case)
        rows.append(row)
        status = "OK  " if row["correct"] else "FAIL"
        print(f"[{i}/{len(cases)}] {status} {row['id']} route={row['predicted_route']} "
              f"attempts={row['attempts']} calls={row['llm_calls']} {row['latency_s']}s {row['notes']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate the agent on the test cases.")
    parser.add_argument("--route", choices=["data_query", "concept", "report"])
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--max-attempts", type=int, default=MAX_SQL_ATTEMPTS)
    parser.add_argument("--output", default=None, help="CSV path (default: eval/results/eval.csv)")
    args = parser.parse_args()

    cases = load_cases(args.route, args.ids)
    rows = run_eval(cases, args.max_attempts)
    output = Path(args.output) if args.output else RESULTS_DIR / "eval.csv"
    save_csv(rows, output)
    print_summary(rows)
    print(f"\nSaved {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
