# File: tests/test_filter.py
"""
Unit tests for src/filter_engine.py
"""

import unittest
from src.filter_engine import (
    deduplicate_articles,
    find_matching_keywords,
    filter_and_score_articles,
)


class TestFilterEngine(unittest.TestCase):

    def setUp(self):
        """Creates reusable mock articles before each test method runs."""
        self.sample_articles = [
            {
                "title": "OpenAI releases new Python SDK for AI agents",
                "link": "https://example.com/article-1",
                "published": "Mon, 19 Oct 2026",
                "summary": "Developers can build Machine Learning tools faster.",
                "source": "Tech News",
            },
            {
                "title": "Daily train schedule updated for monsoon season",
                "link": "https://example.com/article-2",
                "published": "Mon, 19 Oct 2026",
                "summary": "Passengers said the new timing helps commuters.",
                "source": "City Wire",
            },
            {
                "title": "Python 3.15 boosts performance",
                "link": "https://example.com/article-3",
                "published": "Mon, 19 Oct 2026",
                "summary": "Core language update improves speed.",
                "source": "Dev Weekly",
            },
        ]

    def test_word_boundary_prevents_false_ai_matches(self):
        """'AI' should NOT match words like 'daily', 'train', or 'said'."""
        false_positive_text = "Daily train passengers said email is working."
        matches = find_matching_keywords(false_positive_text, ["AI"])
        self.assertEqual(matches, [])

    def test_case_insensitive_keyword_matching(self):
        """Should match keywords regardless of uppercase/lowercase differences."""
        text = "Building machine learning apps with python and ai."
        matches = find_matching_keywords(text, ["AI", "Python", "Machine Learning"])
        self.assertEqual(matches, ["AI", "Python", "Machine Learning"])

    def test_deduplicate_articles_removes_duplicate_links(self):
        """Should keep only the first occurrence when two articles share a link."""
        duplicated_list = [
            self.sample_articles[0],
            self.sample_articles[0],  # Exact duplicate URL
            self.sample_articles[2],
        ]
        unique = deduplicate_articles(duplicated_list)
        self.assertEqual(len(unique), 2)
        self.assertEqual(unique[0]["link"], "https://example.com/article-1")
        self.assertEqual(unique[1]["link"], "https://example.com/article-3")

    def test_filter_and_score_sorts_by_relevance(self):
        """Should filter out non-matches and rank multi-keyword matches first."""
        keywords = ["AI", "Python", "Machine Learning"]
        results = filter_and_score_articles(self.sample_articles, keywords)

        # Article 2 ('Daily train...') should be filtered out completely
        self.assertEqual(len(results), 2)

        # Article 1 matches all 3 keywords (score 3) -> should be ranked #1
        self.assertEqual(results[0]["link"], "https://example.com/article-1")
        self.assertEqual(results[0]["score"], 3)

        # Article 3 matches 1 keyword ('Python', score 1) -> should be ranked #2
        self.assertEqual(results[1]["link"], "https://example.com/article-3")
        self.assertEqual(results[1]["score"], 1)


if __name__ == "__main__":
    unittest.main()