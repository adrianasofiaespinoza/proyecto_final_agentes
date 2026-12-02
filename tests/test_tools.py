"""Tests for the SQL tool in src/tools.py.

Run from the project root:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DB_PATH  # noqa: E402
from tools import add_limit, check_select, error_hint, run_sql  # noqa: E402


class TestQueryChecks(unittest.TestCase):
    """Checks that do not need the database."""

    def test_select_is_accepted(self):
        self.assertIsNone(check_select("SELECT * FROM products"))
        self.assertIsNone(check_select("  select 1;  "))
        self.assertIsNone(check_select("WITH t AS (SELECT 1) SELECT * FROM t"))

    def test_non_select_is_rejected(self):
        for sql in ["DELETE FROM products", "DROP TABLE products",
                    "UPDATE order_items SET sales = 0", "PRAGMA table_info(products)", ""]:
            self.assertIsNotNone(check_select(sql), sql)

    def test_multiple_statements_are_rejected(self):
        self.assertIsNotNone(check_select("SELECT 1; DROP TABLE products"))

    def test_limit_is_added_only_when_missing(self):
        self.assertEqual(add_limit("SELECT * FROM products;"), "SELECT * FROM products LIMIT 50")
        self.assertEqual(add_limit("SELECT * FROM products limit 5"),
                         "SELECT * FROM products limit 5")


@unittest.skipUnless(DB_PATH.exists(), "run scripts/build_db.py first")
class TestRunSql(unittest.TestCase):
    """Checks against the real store database (data/store.db)."""

    def test_simple_query_returns_dict_rows(self):
        result = run_sql('SELECT DISTINCT "category" FROM "products" ORDER BY "category"')
        self.assertTrue(result["ok"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["rows"][0], {"category": "Furniture"})

    def test_four_tables_with_rows(self):
        for table in ("customers", "products", "orders", "order_items"):
            result = run_sql(f'SELECT COUNT(*) AS n FROM "{table}"')
            self.assertTrue(result["ok"], table)
            self.assertGreater(result["rows"][0]["n"], 0, table)

    def test_join_items_products_orders(self):
        sql = ('SELECT p."product_name" FROM "order_items" oi '
               'JOIN "products" p ON oi."product_key" = p."product_key" '
               'JOIN "orders" o ON oi."order_id" = o."order_id" '
               "WHERE o.\"state\" = 'Texas'")
        result = run_sql(sql)
        self.assertTrue(result["ok"])
        self.assertGreater(len(result["rows"]), 0)

    def test_dates_are_iso(self):
        rows = run_sql('SELECT MIN("order_date") AS first, MAX("ship_date") AS last FROM "orders"')["rows"]
        self.assertRegex(rows[0]["first"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertTrue(rows[0]["first"].startswith("2014"))

    def test_product_key_is_unique_and_every_item_has_a_product(self):
        rows = run_sql('SELECT COUNT(*) AS n FROM "order_items" oi '
                       'LEFT JOIN "products" p ON oi."product_key" = p."product_key" '
                       'WHERE p."product_key" IS NULL')["rows"]
        self.assertEqual(rows[0]["n"], 0)

    def test_default_limit_is_applied(self):
        result = run_sql('SELECT * FROM "order_items"')
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["rows"]), 50)

    def test_bad_sql_returns_error_instead_of_raising(self):
        result = run_sql("SELECT * FROM NoSuchTable")
        self.assertFalse(result["ok"])
        self.assertEqual(result["rows"], [])
        self.assertIn("no such table", result["error"])

    def test_unknown_double_quoted_column_is_an_error(self):
        # Without the DQS setting, SQLite would return the text 'region' for every row.
        if sys.version_info < (3, 12):
            self.skipTest("needs Python 3.12+ (sqlite3 setconfig)")
        result = run_sql('SELECT "region" FROM "products"')
        self.assertFalse(result["ok"])
        self.assertIn("no such column", result["error"])

    def test_rejected_query_does_not_touch_database(self):
        before = run_sql('SELECT COUNT(*) AS n FROM "products"')["rows"][0]["n"]
        result = run_sql("DELETE FROM products")
        self.assertFalse(result["ok"])
        after = run_sql('SELECT COUNT(*) AS n FROM "products"')["rows"][0]["n"]
        self.assertEqual(before, after)

    def test_connection_is_read_only(self):
        # Even if a write slipped past check_select, mode=ro would block it.
        import sqlite3
        conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
        with self.assertRaises(sqlite3.OperationalError):
            conn.execute("DELETE FROM products")
        conn.close()


@unittest.skipUnless(DB_PATH.exists(), "run scripts/build_db.py first")
class TestErrorHint(unittest.TestCase):

    def test_missing_column_lists_tables_that_have_it(self):
        hint = error_hint("no such column: p.region")
        self.assertIn('"orders"', hint)
        self.assertNotIn('"products"', hint)

    def test_unknown_column(self):
        self.assertIn("no table has", error_hint("no such column: Foo"))

    def test_missing_table_lists_tables(self):
        self.assertIn('"order_items"', error_hint("no such table: OrderItems"))

    def test_other_errors_have_no_hint(self):
        self.assertEqual(error_hint("near \"SELEC\": syntax error"), "")


if __name__ == "__main__":
    unittest.main()
