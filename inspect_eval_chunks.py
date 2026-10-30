
from rag_pipeline import collection

documents = [
    "sample_notes.txt",
    "python_notes.txt",
    "documind_test_notes.pdf"
]

for source in documents:

    print("\n" + "=" * 70)
    print("DOCUMENT:", source)
    print("=" * 70)

    results = collection.get(
        where={"source": source},
        include=["documents", "metadatas"]
    )

    records = sorted(
        zip(results["documents"], results["metadatas"]),
        key=lambda item: item[1].get("chunk_index", -1)
    )

    for document, metadata in records:

        print("\nChunk:", metadata["chunk_index"])
        print("Page:", metadata.get("page_number", "N/A"))
        print("Text:", document[:500])
