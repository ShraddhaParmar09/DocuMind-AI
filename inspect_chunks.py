
from rag_pipeline import collection

results = collection.get(
    include=["documents", "metadatas"]
)

for chunk_id, document, metadata in zip(
    results["ids"],
    results["documents"],
    results["metadatas"]
):
    print("\n" + "=" * 70)
    print("ID:", chunk_id)
    print("Source:", metadata.get("source"))
    print("Chunk:", metadata.get("chunk_index"))
    print("Text:", document)
