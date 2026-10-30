
from rag_pipeline import collection, retrieve_chunks

K = 5

THRESHOLDS = [0.20, 0.30, 0.40, 0.50]

test_cases = [
    {
        "question": "What does RAG stand for?",
        "relevant_chunks": {
            ("sample_notes.txt", 0),
            ("documind_test_notes.pdf", 1),
            ("documind_test_notes.pdf", 2),
        }
    },
    {
        "question": "What does a vector database help retrieve?",
        "relevant_chunks": {
            ("sample_notes.txt", 1),
            ("documind_test_notes.pdf", 9),
            ("documind_test_notes.pdf", 10),
        }
    },
    {
        "question": "What are embeddings?",
        "relevant_chunks": {
            ("sample_notes.txt", 0),
            ("sample_notes.txt", 1),
            ("documind_test_notes.pdf", 5),
            ("documind_test_notes.pdf", 6),
            ("documind_test_notes.pdf", 7),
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
        "question": "What do functions help organize?",
        "relevant_chunks": {
            ("python_notes.txt", 0),
            ("python_notes.txt", 1),
            ("documind_test_notes.pdf", 16),
        }
    },
    {
        "question": "What is machine learning?",
        "relevant_chunks": {
            ("sample_notes.txt", 4),
            ("documind_test_notes.pdf", 18),
        }
    },
]


def evaluate_thresholds():

    if collection.count() == 0:
        print("No documents indexed.")
        return

    # Retrieve the same top 5 chunks once per question.
    # This keeps retrieval rankings identical across thresholds.
    retrieved_results = []

    for test in test_cases:
        retrieved = retrieve_chunks(
            query=test["question"],
            collection=collection,
            k=K
        )

        retrieved_results.append(retrieved)

    print("\n" + "=" * 75)
    print("SIMILARITY THRESHOLD EXPERIMENT")
    print("=" * 75)

    all_results = {}

    for threshold in THRESHOLDS:

        total_relevant = 0
        total_retrieved = 0
        total_relevant_available = 0
        total_context_chunks = 0

        print(f"\n\n{'#' * 65}")
        print(f"THRESHOLD = {threshold:.2f}")
        print("#" * 65)

        for index, (test, retrieved) in enumerate(
            zip(test_cases, retrieved_results),
            start=1
        ):

            relevant_chunks = test["relevant_chunks"]

            filtered_chunks = [
                item for item in retrieved
                if item["similarity"] >= threshold
            ]

            retrieved_keys = {
                (item["source"], item["chunk_index"])
                for item in filtered_chunks
            }

            relevant_found = retrieved_keys & relevant_chunks

            total_relevant += len(relevant_found)
            total_retrieved += len(filtered_chunks)
            total_relevant_available += len(relevant_chunks)
            total_context_chunks += len(filtered_chunks)

            precision = (
                len(relevant_found) / len(filtered_chunks)
                if filtered_chunks else 0
            )

            recall = len(relevant_found) / len(relevant_chunks)

            print(f"\nTest {index}: {test['question']}")
            print(f"Retrieved after filtering: {len(filtered_chunks)}")
            print(f"Relevant chunks found: {len(relevant_found)}")
            print(f"Precision: {precision:.2f}")
            print(f"Recall: {recall:.2f}")

        overall_precision = (
            total_relevant / total_retrieved
            if total_retrieved else 0
        )

        overall_recall = (
            total_relevant / total_relevant_available
            if total_relevant_available else 0
        )

        average_context = total_context_chunks / len(test_cases)

        all_results[threshold] = {
            "precision": overall_precision,
            "recall": overall_recall,
            "average_context": average_context
        }

    print("\n" + "=" * 75)
    print("FINAL THRESHOLD COMPARISON")
    print("=" * 75)

    print(
        f"{'Threshold':<15}"
        f"{'Precision':<15}"
        f"{'Recall':<15}"
        f"{'Avg Context':<15}"
    )

    print("-" * 75)

    for threshold, scores in all_results.items():
        print(
            f"{threshold:<15.2f}"
            f"{scores['precision']:<15.2f}"
            f"{scores['recall']:<15.2f}"
            f"{scores['average_context']:<15.2f}"
        )

    print("=" * 75)


if __name__ == "__main__":
    evaluate_thresholds()
