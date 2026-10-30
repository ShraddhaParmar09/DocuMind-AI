
from rag_pipeline import (
    get_indexed_documents,
    get_document_count
)


print("\n========== INDEXED DOCUMENTS ==========\n")

documents = get_indexed_documents()

if not documents:
    print("No documents found.")

else:
    for document in documents:

        print("Document:", document["name"])
        print("Chunks:", document["chunk_count"])
        print("Path:", document["source_path"])
        print("-----------------------------------")

print("\nTotal documents:", len(documents))


from rag_pipeline import collection

result = collection.get(
    where={"source": "documind_test_notes.pdf"},
    include=["documents", "metadatas"]
)

print("\n========== PDF PAGE METADATA ==========\n")

for metadata, document in zip(
    result["metadatas"],
    result["documents"]
):
    print("Chunk:", metadata["chunk_index"])
    print("Page:", metadata.get("page_number", "Not available"))
    print("Text:", document[:100])
    print("-----------------------------------")
