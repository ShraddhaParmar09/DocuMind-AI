
from rag_pipeline import collection, retrieve_chunks


K_VALUES = [3, 5, 7]


# Human-annotated relevant chunks.
# A chunk is relevant if it contains useful evidence
# for answering the corresponding question.

TEST_CASES = [
    {
        "question": "What does RAG stand for?",
        "relevant_chunks": {
            ("sample_notes.txt", 0),
            ("documind_test_notes.pdf", 2),
        }
    },
    {
        "question": "What does a vector database help retrieve?",
        "relevant_chunks": {
            ("sample_notes.txt", 0),
            ("documind_test_notes.pdf", 9),
            ("documind_test_notes.pdf", 10),
        }
    },
    {
        "question": "What are embeddings?",
        "relevant_chunks": {
            ("sample_notes.txt", 0),
            ("documind_test_notes.pdf", 6),
            ("documind_test_notes.pdf", 7),
            ("documind_test_notes.pdf", 8),
        }
    },
    {
        "question": "Which programming language supports lists, dictionaries, tuples, and sets?",
        "relevant_chunks": {
            ("python_notes.txt", 0),
            ("documind_test_notes.pdf", 16),
        }
    },
    {
        "question": "What do Python functions help organize?",
        "relevant_chunks": {
            ("python_notes.txt", 0),
            ("documind_test_notes.pdf", 16),
        }
    },
    {
        "question": "What is machine learning?",
        "relevant_chunks": {
            ("sample_notes.txt", 0),
            ("documind_test_notes.pdf", 18),
        }
    },
]


def baseline_retrieve(query, k):
    """
    Original ChromaDB similarity-based top-K retrieval.
    No source-diversity selection is applied.
    """

    results = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "source": metadata.get("source", "Unknown"),
            "chunk_index": metadata.get("chunk_index", -1),
            "text": document,
            "similarity": 1 - distance
        })

    return retrieved


def calculate_metrics(retrieved, relevant_chunks, k):
    """
    Calculate Precision@K, Recall@K and MRR.
    """

    retrieved_chunks = [
        (item["source"], item["chunk_index"])
        for item in retrieved[:k]
    ]

    relevant_retrieved = [
        chunk for chunk in retrieved_chunks
        if chunk in relevant_chunks
    ]

    precision = (
        len(relevant_retrieved) / len(retrieved_chunks)
        if retrieved_chunks else 0
    )

    recall = (
        len(set(relevant_retrieved)) / len(relevant_chunks)
        if relevant_chunks else 0
    )

    reciprocal_rank = 0

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if chunk in relevant_chunks:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


def evaluate_strategy(strategy_name, retrieval_function, k):
    precision_scores = []
    recall_scores = []
    mrr_scores = []

    print("\n" + "=" * 75)
    print(f"{strategy_name} | K = {k}")
    print("=" * 75)

    for index, test in enumerate(TEST_CASES, start=1):
        question = test["question"]
        relevant_chunks = test["relevant_chunks"]

        retrieved = retrieval_function(question, k)

        precision, recall, mrr = calculate_metrics(
            retrieved,
            relevant_chunks,
            k
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        mrr_scores.append(mrr)

        print(f"\nQuestion {index}: {question}")

        for rank, item in enumerate(retrieved, start=1):
            key = (item["source"], item["chunk_index"])
            relevant = key in relevant_chunks

            print(
                f"Rank {rank} | "
                f"{item['source']} | "
                f"Chunk {item['chunk_index']} | "
                f"Similarity: {item['similarity']:.4f} | "
                f"Relevant: {relevant}"
            )

        print(f"Precision@{k}: {precision:.2f}")
        print(f"Recall@{k}: {recall:.2f}")
        print(f"MRR: {mrr:.2f}")

    return {
        "precision": sum(precision_scores) / len(precision_scores),
        "recall": sum(recall_scores) / len(recall_scores),
        "mrr": sum(mrr_scores) / len(mrr_scores)
    }


def evaluate_retrieval():

    if collection.count() == 0:
        print("No documents indexed.")
        return

    all_results = {}

    strategies = {
        "Baseline": baseline_retrieve,
        "Source Diversity": lambda query, k: retrieve_chunks(
            query=query,
            collection=collection,
            k=k
        )
    }

    for k in K_VALUES:

        for strategy_name, retrieval_function in strategies.items():

            scores = evaluate_strategy(
                strategy_name,
                retrieval_function,
                k
            )

            all_results[(strategy_name, k)] = scores

    print("\n" + "=" * 85)
    print("FINAL RETRIEVAL STRATEGY COMPARISON")
    print("=" * 85)

    print(
        f"{'Strategy':<22}"
        f"{'K':<8}"
        f"{'Precision':<15}"
        f"{'Recall':<15}"
        f"{'MRR':<12}"
    )

    print("-" * 85)

    for (strategy, k), scores in all_results.items():

        print(
            f"{strategy:<22}"
            f"{k:<8}"
            f"{scores['precision']:<15.3f}"
            f"{scores['recall']:<15.3f}"
            f"{scores['mrr']:<12.3f}"
        )

    print("=" * 85)


if __name__ == "__main__":
    evaluate_retrieval()
