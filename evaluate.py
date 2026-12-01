"""Run answer and retrieval evaluations, each using temporary Chroma storage."""

from evaluate_answers import evaluate as evaluate_answers
from evaluate_retrieval import evaluate_retrieval


def evaluate():
    answer_metrics = evaluate_answers()
    retrieval_metrics = evaluate_retrieval()
    return {"answers": answer_metrics, "retrieval": retrieval_metrics}


if __name__ == "__main__":
    evaluate()
