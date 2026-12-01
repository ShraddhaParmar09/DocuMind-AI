import unittest

from rag_pipeline import create_chunks


class ChunkingTests(unittest.TestCase):
    def test_chunks_respect_size_and_overlap_oversized_unbroken_text(self):
        source = "x" * 2350
        chunks = create_chunks([source], chunk_size=400, overlap=40)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 400 for chunk in chunks))
        self.assertTrue(all(chunk in source for chunk in chunks))

        covered = [False] * len(source)
        cursor = 0
        for chunk in chunks:
            start = source.find(chunk, cursor)
            self.assertGreaterEqual(start, 0)
            for index in range(start, start + len(chunk)):
                covered[index] = True
            cursor = max(cursor, start + len(chunk) - 40)
        self.assertTrue(all(covered))

    def test_paragraph_chunking_keeps_each_nonempty_block(self):
        chunks = create_chunks(
            ["first paragraph", "", "second paragraph"],
            chunk_size=40,
            overlap=5,
        )
        self.assertEqual(len(chunks), 1)
        self.assertIn("first paragraph", chunks[0])
        self.assertIn("second paragraph", chunks[0])

    def test_invalid_chunk_parameters_raise(self):
        for size, overlap in ((0, 0), (10, -1), (10, 10)):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    create_chunks(["text"], chunk_size=size, overlap=overlap)


if __name__ == "__main__":
    unittest.main()
