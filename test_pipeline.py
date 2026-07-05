import unittest
import os
import numpy as np
import config
import utils
import embeddings
import search

class TestAIPaperSearchPipeline(unittest.TestCase):
    
    def setUp(self):
        """Sets up a clean testing environment."""
        self.raw_dirty_text = "This is a paper\nabout  deep learning   and AI.   "
        self.sample_papers = [
            {
                "id": 0,
                "title": "Paper A",
                "authors": "Author A",
                "category": "Vision",
                "abstract": "This is a paper about computer vision and image segmentation.",
                "year": "2025",
                "journal": "CVPR"
            },
            {
                "id": 1,
                "title": "Paper B",
                "authors": "Author B",
                "category": "NLP",
                "abstract": "This is a paper about transformer models and natural language processing.",
                "year": "2025",
                "journal": "ACL"
            }
        ]

    def test_config_paths(self):
        """Verifies config paths are correctly defined and typed."""
        self.assertIsInstance(config.INDEX_PATH, str)
        self.assertIsInstance(config.EMBEDDINGS_CACHE_PATH, str)
        self.assertIsInstance(config.DATASET_PATH, str)
        self.assertEqual(config.TOP_K, 5)

    def test_clean_text(self):
        """Verifies text cleaning replaces newlines and collapses whitespace correctly."""
        cleaned = utils.clean_text(self.raw_dirty_text)
        self.assertEqual(cleaned, "This is a paper about deep learning and AI.")
        self.assertEqual(utils.clean_text(None), "")

    def test_load_papers(self):
        """Verifies database loads correctly and defaults are returned if missing."""
        papers = utils.load_papers()
        self.assertIsInstance(papers, list)
        self.assertTrue(len(papers) > 0)
        first_paper = papers[0]
        self.assertIn("title", first_paper)
        self.assertIn("abstract", first_paper)
        self.assertIn("id", first_paper)

    def test_embedding_engine_fallback(self):
        """Verifies the EmbeddingEngine fallback initialization and capabilities."""
        engine = embeddings.get_embedding_engine()
        self.assertIsNotNone(engine)
        self.assertIn(engine.mode, ["sentence_transformers", "tfidf", "keyword_overlap"])

    def test_search_papers(self):
        """Verifies search_papers function returns ranked results with scores."""
        results = search.search_papers("vision", papers=self.sample_papers, k=1)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0]["title"], "Paper A")
        self.assertIn("score", results[0])

if __name__ == "__main__":
    unittest.main()
