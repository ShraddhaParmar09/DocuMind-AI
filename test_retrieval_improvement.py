
from rag_pipeline import collection, answer_question

test_questions = [
    "What does RAG stand for?",
    "What are embeddings?",
    "What do Python functions help organize?",
    "Who created Python?"
]

for question in test_questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    result = answer_question(
        query=question,
        collection=collection,
        k=3,
        similarity_threshold=0.30
    )

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    for source in result["sources"]:
        print(
            f"- {source['source']} | "
            f"Chunk: {source['chunk_index']} | "
            f"Similarity: {source['similarity']:.4f}"
        )
