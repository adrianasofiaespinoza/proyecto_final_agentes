"""Experiments E1, E2 and E3. Each one saves a CSV in eval/results/ and prints a summary.
eval/experiments.ipynb loads these CSVs and shows the tables for the report.

Usage (from the project root, with Ollama running):
    python eval/run_experiments.py e1      # SQL generation: 3 inference configs x 3 runs
    python eval/run_experiments.py e2      # router: zero-shot vs few-shot vs chain-of-thought
    python eval/run_experiments.py e3      # full agent with vs without the retry loop
    python eval/run_experiments.py e3_creative   # same, with the "creative" SQL config, 3 runs
    python eval/run_experiments.py all
"""

import csv
import sys
import time

# run_eval adds src/ to sys.path, so chains and tools can be imported after it.
from run_eval import RESULTS_DIR, load_cases, rows_match, run_eval

import chains  # noqa: E402
from tools import run_sql  # noqa: E402

# ---------------------------------------------------------------------------
# E1: generate_sql with 3 inference configurations, 3 repeated runs each.
# Only the SQL step is tested (one attempt, no retry loop), on the data_query cases.
# The agent itself uses temperature 0.1 (config.py), close to "deterministic".
# ---------------------------------------------------------------------------
E1_CONFIGS = {
    "deterministic": {"temperature": 0.0, "top_p": 0.9, "top_k": 20},
    "balanced": {"temperature": 0.5, "top_p": 0.9, "top_k": 40},
    "creative": {"temperature": 1.0, "top_p": 0.95, "top_k": 100},
}
E1_RUNS = 3


def normalize_sql(sql: str) -> str:
    """Compare queries ignoring spaces, line breaks and upper/lower case."""
    return " ".join(sql.split()).lower().rstrip(";")


def experiment_e1() -> list[dict]:
    cases = load_cases(route="data_query")
    rows = []
    for config_name, params in E1_CONFIGS.items():
        for case in cases:
            expected = run_sql(case["expected_sql"])
            for run in range(1, E1_RUNS + 1):
                start = time.perf_counter()
                query, _, fallback = chains.generate_sql_query(case["question"], **params)
                latency = time.perf_counter() - start
                result = run_sql(query.sql)
                correct = result["ok"] and rows_match(expected["rows"], result["rows"],
                                                      case.get("ordered", False))
                rows.append({"config": config_name, "id": case["id"], "run": run,
                             "correct": correct, "sql_ok": result["ok"], "parse_fallback": fallback,
                             "latency_s": round(latency, 1), "sql": query.sql})
                print(f"E1 {config_name:<13} {case['id']} run {run}: "
                      f"{'OK  ' if correct else 'FAIL'} {latency:.1f}s")
    save_csv_rows(rows, "e1_sql_configs.csv")
    summarize_e1(rows)
    return rows


def summarize_e1(rows: list[dict]) -> None:
    print(f"\nE1 {'config':<14}{'accuracy':>10}{'same SQL 3/3':>14}{'same result 3/3':>17}{'avg s':>8}")
    for config_name in E1_CONFIGS:
        group = [r for r in rows if r["config"] == config_name]
        ids = sorted({r["id"] for r in group})
        same_sql = same_result = 0
        for case_id in ids:
            runs = [r for r in group if r["id"] == case_id]
            same_sql += len({normalize_sql(r["sql"]) for r in runs}) == 1
            same_result += len({r["correct"] for r in runs}) == 1
        accuracy = sum(r["correct"] for r in group) / len(group)
        print(f"   {config_name:<14}{accuracy:>9.0%}{same_sql:>10}/{len(ids):<3}"
              f"{same_result:>13}/{len(ids):<3}{sum(r['latency_s'] for r in group) / len(group):>8.1f}")


# ---------------------------------------------------------------------------
# E2: router prompt versions, on all test cases (no conversation history).
# ---------------------------------------------------------------------------
def experiment_e2() -> list[dict]:
    cases = load_cases()
    rows = []
    for version in ("zero_shot", "few_shot", "cot"):
        for case in cases:
            start = time.perf_counter()
            decision, calls, fallback = chains.route_question(case["question"], version=version)
            latency = time.perf_counter() - start
            rows.append({"version": version, "id": case["id"],
                         "expected_route": case["expected_route"], "predicted_route": decision.route,
                         "correct": decision.route == case["expected_route"],
                         "confidence": decision.confidence, "llm_calls": calls,
                         "parse_fallback": fallback, "latency_s": round(latency, 2)})
            print(f"E2 {version:<10} {case['id']}: {decision.route:<10} "
                  f"{'OK' if rows[-1]['correct'] else 'FAIL'} {latency:.1f}s")
    save_csv_rows(rows, "e2_router.csv")
    print(f"\nE2 {'version':<11}{'accuracy':>10}{'avg s':>8}{'parse retries':>15}{'fallbacks':>11}")
    for version in ("zero_shot", "few_shot", "cot"):
        group = [r for r in rows if r["version"] == version]
        print(f"   {version:<11}{sum(r['correct'] for r in group) / len(group):>9.0%}"
              f"{sum(r['latency_s'] for r in group) / len(group):>8.2f}"
              f"{sum(r['llm_calls'] - 1 for r in group):>15}{sum(r['parse_fallback'] for r in group):>11}")
    return rows


# ---------------------------------------------------------------------------
# E3: full agent on the data_query cases, retry loop on (3 attempts) vs off (1 attempt).
# With the normal config (temperature 0.1) no case needed a retry, so "e3_creative" runs
# the same comparison with the "creative" SQL config of E1, which makes more errors.
# It repeats each variant E3_CREATIVE_RUNS times because the errors are random.
# ---------------------------------------------------------------------------
E3_CREATIVE_RUNS = 3


def experiment_e3(sql_params=None, runs=1, filename="e3_retry.csv") -> list[dict]:
    cases = load_cases(route="data_query")
    original = dict(chains.NODE_CONFIG["generate_sql"])
    if sql_params:
        # NODE_CONFIG is the same dict object used by get_llm, so the graph sees the change.
        chains.NODE_CONFIG["generate_sql"].update(sql_params)
    rows = []
    try:
        for run in range(1, runs + 1):
            for label, max_attempts in (("with_retry", 3), ("without_retry", 1)):
                print(f"\nE3 {label} (max_attempts={max_attempts}) run {run}")
                for row in run_eval(cases, max_attempts):
                    rows.append({"variant": label, "run": run, **row})
    finally:
        chains.NODE_CONFIG["generate_sql"].clear()
        chains.NODE_CONFIG["generate_sql"].update(original)
    save_csv_rows(rows, filename)
    print(f"\nE3 {'variant':<15}{'success':>9}{'avg calls':>11}{'avg s':>8}{'retried cases':>15}")
    for label in ("with_retry", "without_retry"):
        group = [r for r in rows if r["variant"] == label]
        print(f"   {label:<15}{sum(r['correct'] for r in group) / len(group):>8.0%}"
              f"{sum(r['llm_calls'] for r in group) / len(group):>11.1f}"
              f"{sum(r['latency_s'] for r in group) / len(group):>8.1f}"
              f"{sum(r['attempts'] > 1 for r in group):>15}")
    return rows


def experiment_e3_creative() -> list[dict]:
    return experiment_e3(sql_params=E1_CONFIGS["creative"], runs=E3_CREATIVE_RUNS,
                         filename="e3_retry_creative.csv")


def save_csv_rows(rows: list[dict], filename: str) -> None:
    """Save a list of dicts as CSV (columns = keys of the first row)."""
    path = RESULTS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {path}")


if __name__ == "__main__":
    experiments = {"e1": experiment_e1, "e2": experiment_e2, "e3": experiment_e3,
                   "e3_creative": experiment_e3_creative}
    selected = sys.argv[1:] or ["all"]
    if selected == ["all"]:
        selected = list(experiments)
    for name in selected:
        experiments[name]()
