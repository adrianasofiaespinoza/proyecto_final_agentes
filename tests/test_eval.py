"""Tests for eval/test_cases.json and the grading functions of eval/run_eval.py (no LLM).

Run from the project root:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from config import DB_PATH  # noqa: E402
from run_eval import grade, load_cases, missing_keywords, rows_match  # noqa: E402
from tools import run_sql  # noqa: E402


@unittest.skipUnless(load_cases(), "eval/test_cases.json is empty: write the Superstore test cases")
class TestCasesFile(unittest.TestCase):

    def test_at_least_20_cases_covering_3_routes(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 20)
        routes = [c["expected_route"] for c in cases]
        self.assertGreaterEqual(routes.count("data_query"), 10)
        self.assertGreaterEqual(routes.count("concept"), 5)
        self.assertGreaterEqual(routes.count("report"), 5)

    def test_ids_are_unique(self):
        ids = [c["id"] for c in load_cases()]
        self.assertEqual(len(ids), len(set(ids)))

    @unittest.skipUnless(DB_PATH.exists(), "run scripts/build_db.py first")
    def test_every_expected_sql_runs_and_returns_rows(self):
        for case in load_cases(route="data_query"):
            result = run_sql(case["expected_sql"])
            self.assertTrue(result["ok"], f"{case['id']}: {result['error']}")
            self.assertGreater(len(result["rows"]), 0, case["id"])
            self.assertLess(len(result["rows"]), 50, case["id"])  # not cut by the LIMIT 50


class TestRowsMatch(unittest.TestCase):
    expected = [{"Name": "A", "Total": 10.0}, {"Name": "B", "Total": 5.5}]

    def test_same_rows_other_column_names_and_extra_column(self):
        predicted = [{"id": 2, "n": "B", "t": 5.499}, {"id": 1, "n": "A", "t": 10}]
        self.assertTrue(rows_match(self.expected, predicted, ordered=False))

    def test_order_matters_only_when_ordered(self):
        predicted = [{"n": "B", "t": 5.5}, {"n": "A", "t": 10.0}]
        self.assertTrue(rows_match(self.expected, predicted, ordered=False))
        self.assertFalse(rows_match(self.expected, predicted, ordered=True))

    def test_missing_column_extra_row_or_failed_query(self):
        self.assertFalse(rows_match(self.expected, [{"n": "A"}, {"n": "B"}], ordered=False))
        self.assertFalse(rows_match(self.expected, self.expected + [{"Name": "C", "Total": 1}], False))
        self.assertFalse(rows_match(self.expected, None, ordered=False))


class TestKeywordGrading(unittest.TestCase):

    def test_missing_keywords(self):
        groups = [["Sales", "Ventas"], ["Canon imageCLASS"]]
        self.assertEqual(missing_keywords("## Ventas\n- Canon imageCLASS leads", groups), [])
        self.assertEqual(missing_keywords("## Sales only", groups), [["Canon imageCLASS"]])

    def test_report_grade_checks_route_filters_and_keywords(self):
        case = {"expected_route": "report",
                "criteria": {"filters": {"category": "Furniture", "region": None},
                             "keywords": [["Sales"]]}}
        state = {"route": "report", "filters": {"category": "Furniture", "region": None},
                 "answer": "## Sales ..."}
        self.assertEqual(grade(case, state), (True, ""))
        self.assertFalse(grade(case, {**state, "route": "data_query"})[0])
        self.assertFalse(grade(case, {**state, "filters": {"category": None, "region": None}})[0])


if __name__ == "__main__":
    unittest.main()
