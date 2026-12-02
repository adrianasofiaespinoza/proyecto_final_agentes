"""Tests for prompts and chains that do NOT call the LLM (fast, no Ollama needed).

Run from the project root:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from chains import (  # noqa: E402
    detect_language, extract_filters, profit_branch, report_branches, rows_to_text, sales_branch,
    shipments_branch,
)
from config import DB_PATH  # noqa: E402
from prompts import SQL_EXAMPLES, router_prompts, sql_prompt  # noqa: E402
from tools import run_sql  # noqa: E402


class TestPrompts(unittest.TestCase):

    def test_sql_prompt_has_4_to_5_examples(self):
        self.assertTrue(4 <= len(SQL_EXAMPLES) <= 5)

    def test_prompts_render(self):
        # format_messages fails if a variable is missing or a brace is not escaped.
        sql_prompt.format_messages(question="q", history="h", previous_error="",
                                   format_instructions="f")
        for prompt in router_prompts.values():
            prompt.format_messages(question="q", history="h", format_instructions="f")


@unittest.skipUnless(DB_PATH.exists(), "run scripts/build_db.py first")
class TestFewShotSql(unittest.TestCase):

    def test_every_example_query_runs_and_returns_rows(self):
        for ex in SQL_EXAMPLES:
            result = run_sql(ex["sql"])
            self.assertTrue(result["ok"], f"{ex['question']}: {result['error']}")
            self.assertGreater(len(result["rows"]), 0, ex["question"])


class TestFilters(unittest.TestCase):

    def test_no_filters(self):
        self.assertEqual(extract_filters("Give me a general report"),
                         {"category": None, "region": None})

    def test_english_and_spanish(self):
        self.assertEqual(extract_filters("Report on office supplies in the East"),
                         {"category": "Office Supplies", "region": "East"})
        self.assertEqual(extract_filters("Dame un resumen de muebles en la región oeste"),
                         {"category": "Furniture", "region": "West"})
        self.assertEqual(extract_filters("Panorama de tecnología en el sur"),
                         {"category": "Technology", "region": "South"})

    def test_whole_words_only(self):
        # "west" must not match inside "Midwest", and Spanish "este" ("this") is not East.
        self.assertIsNone(extract_filters("Report for the Midwest")["region"])
        self.assertIsNone(extract_filters("Resumen de este año")["region"])


@unittest.skipUnless(DB_PATH.exists(), "run scripts/build_db.py first")
class TestReportBranches(unittest.TestCase):

    def test_branches_without_filters(self):
        filters = {"category": None, "region": None}
        for branch in (sales_branch, shipments_branch, profit_branch):
            text = branch(filters)
            self.assertNotIn("query failed", text)
            self.assertNotIn("(no rows)", text)

    def test_branches_with_filters(self):
        filters = {"category": "Furniture", "region": "West"}
        self.assertIn("Global Troy Executive Leather Low-Back Tilter", sales_branch(filters))
        self.assertIn("Same Day", shipments_branch(filters))
        profit = profit_branch(filters)
        self.assertIn("Bookcases", profit)   # a Furniture sub-category
        self.assertNotIn("Phones", profit)   # a Technology sub-category

    def test_parallel_returns_three_sections(self):
        tables = report_branches.invoke({"category": None, "region": None})
        self.assertEqual(set(tables), {"sales", "shipments", "profit"})


class TestDetectLanguage(unittest.TestCase):

    def test_languages(self):
        self.assertEqual(detect_language("¿Cuáles son las 3 ciudades con más pedidos?"), "Spanish")
        self.assertEqual(detect_language("Dame un resumen de las ventas de muebles"), "Spanish")
        self.assertEqual(detect_language("Which products were sold most in California?"), "English")
        self.assertEqual(detect_language("What does profit margin mean?"), "English")


class TestRowsToText(unittest.TestCase):

    def test_empty(self):
        self.assertEqual(rows_to_text([]), "(no rows)")

    def test_truncates(self):
        text = rows_to_text([{"a": i} for i in range(25)], max_rows=20)
        self.assertIn("... (5 more rows)", text)


if __name__ == "__main__":
    unittest.main()
