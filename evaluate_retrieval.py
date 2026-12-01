"""Measure retrieval quality on fixed fixtures in a temporary collection."""

from evaluation_utils import (
    RETRIEVAL_CASES,
    populate_evaluation_collection,
    run_retrieval_cases,
    temporary_evaluation_collection,
)


def evaluate_retrieval(k=3, threshold=0.30):
    with temporary_evaluation_collection("retrieval") as isolated_collection:
        populate_evaluation_collection(isolated_collection)
        metrics = run_retrieval_cases(
            isolated_collection,
            RETRIEVAL_CASES,
            k=k,
            threshold=threshold,
        )

    print("DOCUMIND RETRIEVAL EVALUATION (temporary Chroma collection)")
    print(f"Precision@{k}: {metrics['precision']:.3f}")
    print(f"Recall@{k}: {metrics['recall']:.3f}")
    print(f"MRR: {metrics['mrr']:.3f}")
    return metrics


if __name__ == "__main__":
    evaluate_retrieval()
