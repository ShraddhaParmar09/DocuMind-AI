"""MANUAL DATABASE-WRITING UTILITY: indexes fixtures into ./chroma_db."""

from rag_pipeline import prepare_documents

paths = [
    "data/sample_notes.txt",
    "data/python_notes.txt"
]

collection = prepare_documents(paths)

print("\n========== ALL SAMPLE_NOTES RECORDS ==========")

data = collection.get(
    where={"source": "sample_notes.txt"},
    include=["documents", "metadatas"]
)

print("Number of matching records:", len(data["ids"]))

for record_id, document, metadata in zip(
    data["ids"],
    data["documents"],
    data["metadatas"]
):
    print("\nRecord ID:", record_id)
    print("Source path:", metadata.get("source_path"))
    print("Chunk index:", metadata.get("chunk_index"))
    print("Document text:", repr(document[:300]))

print("\n========== TOTAL COLLECTION ==========")
print("Total chunks:", collection.count())


from rag_pipeline import retrieve_chunks

print("\n========== RETRIEVAL TEXT CHECK ==========")

results = retrieve_chunks(
    "What does RAG stand for?",
    collection,
    k=3
)

for result in results:
    print("\nSource:", result["source"])
    print("Chunk index:", result["chunk_index"])
    print("Similarity:", result["similarity"])
    print("Retrieved text:", repr(result["text"][:300]))

print("\n========== SAMPLE NOTES ONLY ==========")

sample_results = collection.query(
    query_texts=["What does RAG stand for?"],
    n_results=1,
    where={"source": "sample_notes.txt"},
    include=["documents", "metadatas", "distances"]
)

for document, metadata, distance in zip(
    sample_results["documents"][0],
    sample_results["metadatas"][0],
    sample_results["distances"][0]
):
    print("Source:", metadata["source"])
    print("Chunk:", metadata["chunk_index"])
    print("Similarity:", 1 - distance)
    print("Text:", repr(document[:300]))
