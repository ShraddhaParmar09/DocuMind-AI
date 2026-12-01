import os
import unittest

from rag_pipeline import (
    choose_upload_source_id,
    delete_document,
    get_document_count,
    get_indexed_documents,
    index_document,
)
from rag_test_support import InMemoryCollection


class DocumentManagementTests(unittest.TestCase):
    def setUp(self):
        self.collection = InMemoryCollection()

    def test_indexing_preserves_page_metadata_and_document_identity(self):
        index_document(
            "[PAGE_NUMBER: 1]\nFirst page evidence.\n\n"
            "[PAGE_NUMBER: 2]\nSecond page evidence.",
            "guide.pdf",
            "C:/fixtures/guide.pdf",
            target_collection=self.collection,
        )
        indexed = self.collection.get(
            where={"source_path": "C:/fixtures/guide.pdf"},
            include=["documents", "metadatas"],
        )
        self.assertEqual(len(indexed["ids"]), 2)
        self.assertEqual(
            [meta["page_number"] for meta in indexed["metadatas"]],
            [1, 2],
        )
        self.assertEqual({meta["source"] for meta in indexed["metadatas"]}, {"guide.pdf"})

    def test_document_listing_count_and_delete_use_injected_collection(self):
        index_document(
            "One document has useful evidence.",
            "notes.txt",
            "C:/fixtures/notes.txt",
            target_collection=self.collection,
        )
        documents = get_indexed_documents(self.collection)
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["chunk_count"], 1)
        self.assertEqual(get_document_count("C:/fixtures/notes.txt", self.collection), 1)
        self.assertEqual(delete_document("C:/fixtures/notes.txt", self.collection), 1)
        self.assertEqual(self.collection.count(), 0)

    def test_same_filename_collision_gets_content_specific_identity(self):
        filename_path = os.path.join("data", "notes.txt")
        original = choose_upload_source_id(filename_path, "first", [])
        different_upload = choose_upload_source_id(
            filename_path,
            "different",
            [{"source_path": original}],
        )
        self.assertEqual(original, os.path.normcase(os.path.abspath(filename_path)))
        self.assertNotEqual(original, different_upload)


if __name__ == "__main__":
    unittest.main()
