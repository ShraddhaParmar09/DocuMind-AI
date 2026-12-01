import unittest

from rag_pipeline import retrieve_chunks
from rag_test_support import InMemoryCollection


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.collection = InMemoryCollection(scores={
            ("query", "a-1"): 0.90,
            ("query", "a-2"): 0.80,
            ("query", "b-1"): 0.75,
            ("query", "c-1"): 0.29,
        })
        self.collection.upsert(
            ids=["a-1", "a-2", "b-1", "c-1"],
            documents=["A high evidence", "A second evidence", "B evidence", "Low evidence"],
            metadatas=[
                {"source": "a.txt", "source_path": "a", "chunk_index": 0},
                {"source": "a.txt", "source_path": "a", "chunk_index": 1},
                {"source": "b.txt", "source_path": "b", "chunk_index": 0},
                {"source": "c.txt", "source_path": "c", "chunk_index": 0},
            ],
        )

    def test_similarity_threshold_and_source_diversity_are_applied(self):
        retrieved = retrieve_chunks(
            "query",
            self.collection,
            k=3,
            similarity_threshold=0.30,
        )
        self.assertEqual(len(retrieved), 3)
        self.assertEqual({item["source_path"] for item in retrieved}, {"a", "b"})
        self.assertNotIn("c-1", {item["id"] for item in retrieved})
        self.assertEqual(retrieved[0]["id"], "a-1")

    def test_threshold_can_return_no_candidates(self):
        self.assertEqual(
            retrieve_chunks("query", self.collection, k=3, similarity_threshold=0.95),
            [],
        )

    def test_empty_collection_returns_no_chunks(self):
        self.assertEqual(retrieve_chunks("query", InMemoryCollection()), [])

    def test_threshold_excludes_0277977_and_includes_boundary_and_higher_score(self):
        scores = {
            ("threshold query", "below"): 0.277977,
            ("threshold query", "equal"): 0.30,
            ("threshold query", "above"): 0.31,
        }
        collection = InMemoryCollection(scores=scores)
        collection.upsert(
            ids=["below", "equal", "above"],
            documents=["below", "equal", "above"],
            metadatas=[
                {"source": "a.txt", "source_path": "a", "chunk_index": index}
                for index in range(3)
            ],
        )
        retrieved = retrieve_chunks(
            "threshold query", collection, k=3, similarity_threshold=0.30
        )
        ids = {item["id"] for item in retrieved}
        self.assertNotIn("below", ids)
        self.assertIn("equal", ids)
        self.assertIn("above", ids)


if __name__ == "__main__":
    unittest.main()
