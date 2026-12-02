"""Tests for the LangGraph agent logic, without calling the LLM.

The LLM functions in chains.py are replaced with fakes (unittest.mock.patch), so we can
check the retry loop, the routing and the memory deterministically and in a few seconds.

Run from the project root:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DB_PATH  # noqa: E402
from graph import ask, build_graph  # noqa: E402
from schemas import RouteDecision, SQLQuery  # noqa: E402

GOOD_SQL = SQLQuery(sql='SELECT "product_name" FROM "products" LIMIT 3', tables=["products"],
                    explanation="ok")
BAD_SQL = SQLQuery(sql='SELECT "region" FROM "products"', tables=["products"],
                   explanation="wrong column")
EMPTY_SQL = SQLQuery(sql="SELECT \"product_name\" FROM \"products\" WHERE \"product_name\" = 'x'",
                     tables=["products"], explanation="no rows")


def fake_route(route):
    return lambda *args, **kwargs: (RouteDecision(route=route, confidence=1.0), 1, False)


def fake_sql_sequence(*queries):
    """generate_sql_query returns these queries one after the other (1 LLM call each)."""
    return [(q, 1, False) for q in queries]


@unittest.skipUnless(DB_PATH.exists(), "run scripts/build_db.py first")
@patch("chains.write_answer", return_value="fake answer")
@patch("chains.route_question", side_effect=fake_route("data_query"))
class TestRetryLoop(unittest.TestCase):

    def test_first_query_works(self, _route, _answer):
        with patch("chains.generate_sql_query", side_effect=fake_sql_sequence(GOOD_SQL)):
            state = ask(build_graph(), "q", "t1")
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(len(state["results"]), 3)
        self.assertIsNone(state["sql_error"])
        self.assertEqual(state["llm_calls"], 3)  # router + sql + answer

    def test_error_then_fixed(self, _route, _answer):
        with patch("chains.generate_sql_query", side_effect=fake_sql_sequence(BAD_SQL, GOOD_SQL)) as gen:
            state = ask(build_graph(), "q", "t2")
        self.assertEqual(state["attempts"], 2)
        self.assertIsNone(state["sql_error"])
        # The second call must receive the failed query and its error (R7).
        second_call = gen.call_args_list[1].kwargs
        self.assertEqual(second_call["previous_sql"], BAD_SQL.sql)
        self.assertIn("no such column", second_call["previous_error"])

    def test_gives_up_after_three_attempts(self, _route, answer):
        with patch("chains.generate_sql_query", side_effect=fake_sql_sequence(BAD_SQL, BAD_SQL, BAD_SQL)):
            state = ask(build_graph(), "q", "t3")
        self.assertEqual(state["attempts"], 3)
        self.assertIsNone(state["results"])
        self.assertEqual(state["answer"], "fake answer")
        result_given_to_answer = answer.call_args.args[2]
        self.assertFalse(result_given_to_answer["ok"])

    def test_no_retry_when_max_attempts_is_1(self, _route, _answer):
        with patch("chains.generate_sql_query", side_effect=fake_sql_sequence(BAD_SQL)):
            state = ask(build_graph(max_attempts=1), "q", "t4")
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["llm_calls"], 3)

    def test_empty_result_is_retried(self, _route, _answer):
        with patch("chains.generate_sql_query", side_effect=fake_sql_sequence(EMPTY_SQL, GOOD_SQL)):
            state = ask(build_graph(), "q", "t5")
        self.assertEqual(state["attempts"], 2)
        self.assertEqual(len(state["results"]), 3)

    def test_memory_keeps_messages_and_resets_fields(self, _route, _answer):
        graph = build_graph()
        with patch("chains.generate_sql_query",
                   side_effect=fake_sql_sequence(BAD_SQL, GOOD_SQL, GOOD_SQL)):
            ask(graph, "first question", "same-thread")
            state = ask(graph, "And for beverages?", "same-thread")
        # 2 questions + 2 answers are remembered in the thread.
        self.assertEqual([m.type for m in state["messages"]], ["human", "ai", "human", "ai"])
        # Per-question fields start again from zero.
        self.assertEqual(state["attempts"], 1)
        self.assertEqual(state["llm_calls"], 3)

    def test_other_thread_has_no_memory(self, _route, _answer):
        graph = build_graph()
        with patch("chains.generate_sql_query", side_effect=fake_sql_sequence(GOOD_SQL, GOOD_SQL)):
            ask(graph, "first question", "thread-a")
            state = ask(graph, "second question", "thread-b")
        self.assertEqual(len(state["messages"]), 2)


@unittest.skipUnless(DB_PATH.exists(), "run scripts/build_db.py first")
class TestOtherRoutes(unittest.TestCase):

    @patch("chains.synthesize_report", return_value="fake report")
    @patch("chains.route_question", side_effect=fake_route("report"))
    def test_report_path(self, _route, synth):
        state = ask(build_graph(), "Report on furniture in the West region", "r1")
        self.assertEqual(state["answer"], "fake report")
        self.assertEqual(state["filters"], {"category": "Furniture", "region": "West"})
        self.assertEqual(set(state["report_tables"]), {"sales", "shipments", "profit"})
        self.assertEqual(state["attempts"], 0)
        self.assertEqual(state["llm_calls"], 2)

    @patch("graph.search_glossary",
           return_value=[Document("Profit margin\nDefinition: ...", metadata={"title": "Profit margin"})])
    @patch("chains.explain_concept", return_value="fake explanation")
    @patch("chains.route_question", side_effect=fake_route("concept"))
    def test_concept_path(self, _route, explain, _search):
        state = ask(build_graph(), "What is the profit margin?", "c1")
        self.assertEqual(state["answer"], "fake explanation")
        self.assertEqual(state["context"], "### Profit margin\nDefinition: ...")
        # The retrieved text is what the explain step receives.
        self.assertEqual(explain.call_args.args[1], state["context"])
        self.assertIsNone(state["sql"])


if __name__ == "__main__":
    unittest.main()
