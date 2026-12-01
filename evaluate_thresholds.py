"""Compare fixed similarity thresholds in a disposable collection."""

from evaluation_utils import (
    RETRIEVAL_CASES,
    populate_evaluation_collection,
    run_retrieval_cases,
    temporary_evaluation_collection,
)


THRESHOLDS = (0.20, 0.30, 0.40, 0.50)


def evaluate_thresholds(k=3):
    with temporary_evaluation_collection("thresholds") as isolated_collection:
        populate_evaluation_collection(isolated_collection)
        results = {
            threshold: run_retrieval_cases(
                isolated_collection,
                RETRIEVAL_CASES,
                k=k,
                threshold=threshold,
            )
            for threshold in THRESHOLDS
        }

    print("DOCUMIND THRESHOLD EVALUATION (temporary Chroma collection)")
    print(f"{'Threshold':<12}{'Precision':<12}{'Recall':<12}{'MRR':<12}")
    for threshold, metrics in results.items():
        print(
            f"{threshold:<12.2f}{metrics['precision']:<12.3f}"
            f"{metrics['recall']:<12.3f}{metrics['mrr']:<12.3f}"
        )
    return results


if __name__ == "__main__":
    evaluate_thresholds()
