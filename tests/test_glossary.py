"""Tests for the glossary and its retriever (RAG, R12).

The first group needs no Ollama. The retrieval group needs Ollama running with
nomic-embed-text (embeddings only, no LLM); it is skipped if Ollama is not available.

Run from the project root:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tools  # noqa: E402


class TestGlossaryFile(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sections = tools.load_glossary_sections()
        cls.titles = [doc.metadata["title"] for doc in cls.sections]

    def test_about_25_terms_and_one_section_per_table(self):
        terms = [t for t in self.titles if not t.startswith("Table: ")]
        tables = [t for t in self.titles if t.startswith("Table: ")]
        self.assertTrue(20 <= len(terms) <= 30, len(terms))
        self.assertEqual(len(tables), 4)

    def test_titles_are_unique(self):
        # The title is used as the Chroma id.
        self.assertEqual(len(self.titles), len(set(self.titles)))

    def test_every_section_has_synonyms(self):
        for doc in self.sections:
            self.assertIn("|", doc.metadata["names"], doc.metadata["title"])

    def test_keyword_match_in_spanish(self):
        found = tools.keyword_matches("¿Qué es el ticket promedio?", self.sections)
        self.assertEqual(found[0].metadata["title"], "Average order value")

    def test_most_specific_name_goes_first(self):
        found = [d.metadata["title"] for d in
                 tools.keyword_matches("¿Qué es el margen de ganancia?", self.sections)]
        self.assertEqual(found[0], "Profit margin")
        self.assertIn("Profit", found)  # the shorter, more general match is still found

    def test_no_keyword_match(self):
        self.assertEqual(tools.keyword_matches("What is customer churn?", self.sections), [])


def ollama_available() -> bool:
    try:
        tools.get_glossary_store()
        return True
    except Exception:
        return False


@unittest.skipUnless(ollama_available(), "Ollama with nomic-embed-text is not running")
class TestRetrieval(unittest.TestCase):

    CASES = [
        ("What does profit margin mean?", "Profit margin"),
        ("¿Qué significa modo de envío?", "Ship mode"),
        ("¿Cómo se calculan las ventas?", "Sales"),
        ("What is a customer segment?", "Segment"),
        ("¿Qué es un cliente recurrente?", "Repeat customer"),
        ("How long does it take to send an order?", "Shipping time"),  # vectors only
    ]

    def test_expected_section_comes_first(self):
        for question, expected in self.CASES:
            titles = [d.metadata["title"] for d in tools.search_glossary(question)]
            self.assertEqual(titles[0], expected, f"{question} -> {titles}")

    def test_returns_k_sections_without_duplicates(self):
        titles = [d.metadata["title"] for d in tools.search_glossary("sales", k=3)]
        self.assertEqual(len(titles), 3)
        self.assertEqual(len(set(titles)), 3)

    def test_context_text_has_titles(self):
        context = tools.format_glossary(tools.search_glossary("ship mode"))
        self.assertTrue(context.startswith("### Ship mode"))


if __name__ == "__main__":
    unittest.main()
