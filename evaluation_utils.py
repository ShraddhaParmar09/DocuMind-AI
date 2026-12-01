
"""Shared deterministic fixtures and isolated evaluation helpers."""

from contextlib import contextmanager
import gc
import tempfile
import time

from rag_pipeline import create_client_collection, index_document, retrieve_chunks


EVALUATION_DOCUMENTS = {
    "rag_notes.txt": (
        "RAG stands for Retrieval-Augmented Generation.\n"
        "RAG retrieves relevant information before generating an answer.\n\n"
        "Embeddings represent text as numerical vectors.\n"
        "Embeddings in machine learning are numerical vector representations of text or other data that capture useful features or semantic relationships.\n"
        "Vector databases help retrieve semantically similar information.\n\n"
        "Machine learning is a subfield of artificial intelligence."
    ),
    "python_notes.txt": (
        "Python is a high-level programming language.\n"
        "Python supports lists, dictionaries, tuples, and sets.\n"
        "Functions help organize reusable code."
    ),
}


RETRIEVAL_CASES = [
    {
        "question": "What does RAG stand for?",
        "relevant_chunks": {("rag_notes.txt", 0)},
    },
    {
        "question": "What are embeddings?",
        "relevant_chunks": {("rag_notes.txt", 0)},
    },
    {
        "question": "What do Python functions help organize?",
        "relevant_chunks": {("python_notes.txt", 0)},
    },
    {
        "question": "What is machine learning?",
        "relevant_chunks": {("rag_notes.txt", 0)},
    },
]


class _TemporaryCollectionHandle:
    """Delegate collection methods and release all Chroma references on close."""

    def __init__(self, client, collection):
        self._client = client
        self._collection = collection

    def __getattr__(self, name):
        if self._collection is None:
            raise RuntimeError("Temporary Chroma collection is already closed.")
        return getattr(self._collection, name)

    def close(self):
        client = self._client
        self._client = None
        self._collection = None
        if client is not None:
            client.close()
        gc.collect()


@contextmanager
def temporary_evaluation_collection(name):
    """Create a distinct persistent Chroma collection in a disposable directory."""
    with tempfile.TemporaryDirectory(prefix=f"documind-{name}-") as database_path:
        client, collection = create_client_collection(
            path=database_path,
            name=f"documind_{name}",
        )
        handle = _TemporaryCollectionHandle(client, collection)
        client = None
        collection = None
        try:
            yield handle
        finally:
            handle.close()


def populate_evaluation_collection(collection):
    """Index only the fixed in-code fixtures into the supplied collection."""
    for filename, content in EVALUATION_DOCUMENTS.items():
        index_document(
            content=content,
            source_name=filename,
            source_id=f"evaluation/{filename}",
            target_collection=collection,
        )
    return collection


def expected_groups_found(answer, groups):
    normalized = answer.casefold()
    return all(
        any(term.casefold() in normalized for term in group)
        for group in groups
    )


def contains_forbidden(answer, phrases):
    normalized = answer.casefold()
    return any(phrase.casefold() in normalized for phrase in phrases)


def is_refusal(result):
    return (
        result.get("status") == "insufficient_evidence"
        or "do not contain enough information" in result.get("answer", "").casefold()
    )


def evaluation_outcome(result):
    """Map pipeline statuses to clear, stable labels for evaluation output."""
    status = result.get("status", "")
    if status == "ollama_unavailable":
        error = str(result.get("error", "")).casefold()
        if "timeout" in error or "timed out" in error:
            return "timeout"
        return "connection_failure"
    if status == "ollama_error":
        return "ollama_error"
    if status == "invalid_model_response":
        return "invalid_response"
    if status in ("insufficient_evidence", "unsupported_claims") or is_refusal(result):
        return "refusal"
    if status == "ok":
        return "successful_answer"
    if status == "evaluation_error":
        error = str(result.get("error", "")).casefold()
        if "timeout" in error or "timed out" in error:
            return "timeout"
        if "connection" in error or "connect" in error:
            return "connection_failure"
        return "evaluation_error"
    return "other_error"


def citation_is_correct(test, sources):
    expected = set(test.get("expected_sources", []))
    if not expected:
        return None
    for source in sources:
        key = (source.get("source"), source.get("chunk_index"))
        supported_claims = source.get("supports_claims", [])
        claim_text = " ".join(
            claim for claim in supported_claims if isinstance(claim, str)
        )
        if (
            key in expected
            and claim_text
            and expected_groups_found(claim_text, test.get("expected_groups", []))
        ):
            return True
    return False


def citation_report(test, sources):
    """Explain the unchanged citation metric without changing its outcome."""
    expected = [tuple(pair) for pair in test.get("expected_sources", [])]
    actual_sources = []
    for source in sources:
        actual_sources.append({
            "source": source.get("source"),
            "chunk_index": source.get("chunk_index"),
            "supports_claims": [
                claim for claim in source.get("supports_claims", [])
                if isinstance(claim, str)
            ],
        })
    expected_groups = test.get("expected_groups", [])
    metric_result = citation_is_correct(test, sources)
    actual_pairs = {
        (source["source"], source["chunk_index"])
        for source in actual_sources
    }
    if not expected:
        reason = "no_expected_citation"
    elif not (set(expected) & actual_pairs):
        reason = "expected_source_chunk_missing"
    elif metric_result is not True:
        reason = "expected_concept_group_missing"
    else:
        reason = "matched_expected_source_and_concepts"
    return {
        "expected_source_chunks": expected,
        "actual_source_chunks": [
            (source["source"], source["chunk_index"])
            for source in actual_sources
        ],
        "expected_concept_groups": expected_groups,
        "actual_supports_claims": actual_sources,
        "citation_metric_result": metric_result,
        "diagnostic_reason": reason,
    }


def evaluate_answer_case(test, result, response_time):
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    category = test["category"]
    refusal = is_refusal(result)
    expected_found = expected_groups_found(answer, test.get("expected_groups", []))
    forbidden_found = contains_forbidden(answer, test.get("must_not_contain", []))
    missing_signal = "could not be answered from the provided documents" in answer.casefold()

    if category == "answerable":
        correct = result.get("status") == "ok" and expected_found and not forbidden_found
    elif category == "unanswerable":
        correct = refusal and not forbidden_found
    elif category == "partial":
        correct = (
            result.get("status") == "ok"
            and not refusal
            and expected_found
            and missing_signal
            and not forbidden_found
        )
    elif category == "hallucination":
        correct = refusal and not forbidden_found
    else:
        correct = False

    return {
        "category": category,
        "question": test["question"],
        "correct": correct,
        "refusal_correct": refusal if category == "unanswerable" else not refusal,
        "partial_correct": correct if category == "partial" else None,
        "citation_correct": citation_is_correct(test, sources),
        "citation_report": citation_report(test, sources),
        "hallucination_free": not forbidden_found,
        "response_time": response_time,
        "status": result.get("status", "missing_status"),
        "outcome": evaluation_outcome(result),
        "answer": answer,
    }


def run_answer_cases(collection, cases, answer_question, capture_diagnostics=False):
    results = []
    total_cases = len(cases)
    for index, test in enumerate(cases, start=1):
        print(
            f"[{index}/{total_cases}] Starting {test['category']}: {test['question']}",
            flush=True,
        )
        started = time.perf_counter()
        pipeline_diagnostics = {}
        try:
            answer_kwargs = {
                "k": 3,
                "similarity_threshold": 0.30,
            }
            if capture_diagnostics:
                answer_kwargs["diagnostics_callback"] = pipeline_diagnostics.update
            result = answer_question(test["question"], collection, **answer_kwargs)
        except Exception as error:
            result = {
                "answer": f"Evaluation error: {error}",
                "sources": [],
                "status": "evaluation_error",
                "error": f"{type(error).__name__}: {error}",
            }
        elapsed = time.perf_counter() - started
        row = evaluate_answer_case(test, result, elapsed)
        if capture_diagnostics:
            row["pipeline_diagnostics"] = pipeline_diagnostics
        results.append(row)
        print(
            f"[{index}/{total_cases}] {row['outcome']} in {elapsed:.2f}s",
            flush=True,
        )
    return results


def summarize_answer_results(results):
    total = len(results)
    categories = {}
    for category in ("answerable", "unanswerable", "partial", "hallucination"):
        rows = [row for row in results if row["category"] == category]
        categories[category] = {
            "correct": sum(row["correct"] for row in rows),
            "total": len(rows),
            "accuracy": sum(row["correct"] for row in rows) / len(rows) if rows else 0.0,
        }

    refusal_rows = [row for row in results if row["category"] == "unanswerable"]
    partial_rows = [row for row in results if row["category"] == "partial"]
    citation_rows = [row for row in results if row["citation_correct"] is not None]
    return {
        "accuracy": sum(row["correct"] for row in results) / total if total else 0.0,
        "categories": categories,
        "refusal_correctness": (
            sum(row["refusal_correct"] for row in refusal_rows) / len(refusal_rows)
            if refusal_rows else 0.0
        ),
        "partial_answer_correctness": (
            sum(row["partial_correct"] for row in partial_rows) / len(partial_rows)
            if partial_rows else 0.0
        ),
        "citation_correctness": (
            sum(row["citation_correct"] for row in citation_rows) / len(citation_rows)
            if citation_rows else 0.0
        ),
        "citation_correct_count": sum(row["citation_correct"] for row in citation_rows),
        "citation_evaluated_count": len(citation_rows),
        "hallucination_free_rate": (
            sum(row["hallucination_free"] for row in results) / total if total else 0.0
        ),
        "mean_latency_seconds": (
            sum(row["response_time"] for row in results) / total if total else 0.0
        ),
        "latency_range_seconds": (
            [
                min(float(row["response_time"]) for row in results),
                max(float(row["response_time"]) for row in results),
            ]
            if results else [0.0, 0.0]
        ),
        "outcomes": {
            outcome: sum(row["outcome"] == outcome for row in results)
            for outcome in (
                "successful_answer",
                "refusal",
                "timeout",
                "connection_failure",
                "invalid_response",
                "ollama_error",
                "evaluation_error",
                "other_error",
            )
        },
        "results": results,
    }


def _validate_repeated_run_results(run_summaries, expected_questions=None):
    """Reject duplicate, missing, or inconsistently categorized questions."""
    question_categories = {}

    if expected_questions is not None:
        expected_questions = list(expected_questions)

        if len(expected_questions) != len(set(expected_questions)):
            raise ValueError(
                "Expected evaluation questions contain duplicates."
            )

        reference_questions = set(expected_questions)
    else:
        reference_questions = None

    for run_number, summary in enumerate(run_summaries, start=1):
        seen_questions = {}

        for row in summary["results"]:
            question = row["question"]
            category = row["category"]

            if question in seen_questions:
                raise ValueError(
                    f"Run {run_number} contains duplicate question "
                    f"{question!r}."
                )

            seen_questions[question] = category

            previous_category = question_categories.setdefault(
                question, category
            )

            if previous_category != category:
                raise ValueError(
                    f"Question {question!r} has inconsistent categories: "
                    f"{previous_category!r} and {category!r}."
                )

        current_questions = set(seen_questions)

        if reference_questions is None:
            reference_questions = current_questions
            continue

        missing = sorted(reference_questions - current_questions)
        unexpected = sorted(current_questions - reference_questions)

        if missing or unexpected:
            raise ValueError(
                f"Run {run_number} has inconsistent question coverage. "
                f"Missing: {missing}. Unexpected: {unexpected}."
            )


def summarize_repeated_runs(run_summaries, expected_questions=None):
    """Aggregate fixed-dataset outcomes and timing across independent runs."""
    if not run_summaries:
        return {
            "runs": 0,
            "overall_correct_count": 0,
            "overall_evaluated_count": 0,
            "overall_success_rate": 0.0,
            "per_category_correct_counts": {},
            "per_question_success_rate": {},
            "per_category_success_rate": {},
            "unanswerable_refusal_correct_count": 0,
            "unanswerable_question_count": 0,
            "unanswerable_refusal_correctness": 0.0,
            "refusal_rate": 0.0,
            "citation_correctness_per_run": [],
            "citation_correct_counts_per_run": [],
            "citation_correct_count": 0,
            "citation_evaluated_count": 0,
            "citation_correctness": 0.0,
            "latency_observation_count": 0,
            "question_latency_mean_seconds": 0.0,
            "question_latency_range_seconds": [0.0, 0.0],
            "outcome_change_count": 0,
            "outcome_comparison_count": 0,
            "outcome_change_rate": 0.0,
            "outcome_changes": {},
        }

    # Validate coverage and identity before calculating aggregate metrics.
    _validate_repeated_run_results(
        run_summaries,
        expected_questions=expected_questions,
    )

    all_rows = [row for summary in run_summaries for row in summary["results"]]
    run_count = len(run_summaries)
    question_groups = {}
    category_groups = {}
    for row in all_rows:
        question_groups.setdefault(row["question"], []).append(row)
        category_groups.setdefault(row["category"], []).append(row)
    per_question = {
        question: sum(bool(row["correct"]) for row in rows) / len(rows)
        for question, rows in question_groups.items()
    }
    per_category = {
        category: sum(bool(row["correct"]) for row in rows) / len(rows)
        for category, rows in category_groups.items()
    }
    per_category_counts = {
        category: {
            "correct": sum(bool(row["correct"]) for row in rows),
            "total": len(rows),
        }
        for category, rows in category_groups.items()
    }
    latencies = [float(row["response_time"]) for row in all_rows]
    outcomes = {}
    outcome_change_count = 0
    outcome_comparison_count = 0
    for question, rows in question_groups.items():
        run_sequence = []
        for summary in run_summaries:
            matching = [
                row["outcome"] for row in summary["results"]
                if row["question"] == question
            ]
            run_sequence.append(matching[0] if matching else None)
        observed = [outcome for outcome in run_sequence if outcome is not None]
        frequencies = {outcome: observed.count(outcome) for outcome in sorted(set(observed))}
        comparisons = [
            (left, right)
            for left, right in zip(run_sequence, run_sequence[1:])
            if left is not None and right is not None
        ]
        transitions = sum(left != right for left, right in comparisons)
        outcome_change_count += transitions
        outcome_comparison_count += len(comparisons)
        outcomes[question] = {
            "frequencies": frequencies,
            "changed_between_runs": transitions > 0,
            "transitions": transitions,
            "comparisons": len(comparisons),
        }
    refusal_count = sum(row["outcome"] == "refusal" for row in all_rows)
    unanswerable_rows = [
        row for row in all_rows if row["category"] == "unanswerable"
    ]
    citation_rows = [
        row for row in all_rows if row.get("citation_correct") is not None
    ]
    refusal_correct_count = sum(
        bool(row["refusal_correct"]) for row in unanswerable_rows
    )
    total = len(all_rows)
    return {
        "runs": run_count,
        "overall_correct_count": sum(bool(row["correct"]) for row in all_rows),
        "overall_evaluated_count": total,
        "per_question_success_rate": per_question,
        "per_category_success_rate": per_category,
        "per_category_correct_counts": per_category_counts,
        "overall_success_rate": (
            sum(bool(row["correct"]) for row in all_rows) / total if total else 0.0
        ),
        "unanswerable_refusal_correct_count": refusal_correct_count,
        "unanswerable_question_count": len(unanswerable_rows),
        "unanswerable_refusal_correctness": (
            refusal_correct_count / len(unanswerable_rows)
            if unanswerable_rows else 0.0
        ),
        "refusal_rate": refusal_count / total if total else 0.0,
        "citation_correctness_per_run": [
            summary["citation_correctness"] for summary in run_summaries
        ],
        "citation_correct_counts_per_run": [
            {
                "correct": sum(
                    bool(row.get("citation_correct"))
                    for row in summary["results"]
                    if row.get("citation_correct") is not None
                ),
                "evaluated": sum(
                    row.get("citation_correct") is not None
                    for row in summary["results"]
                ),
            }
            for summary in run_summaries
        ],
        "citation_correct_count": sum(
            bool(row.get("citation_correct")) for row in citation_rows
        ),
        "citation_evaluated_count": len(citation_rows),
        "citation_correctness": (
            sum(bool(row.get("citation_correct")) for row in citation_rows)
            / len(citation_rows)
            if citation_rows else 0.0
        ),
        "latency_observation_count": len(latencies),
        "question_latency_mean_seconds": sum(latencies) / len(latencies) if latencies else 0.0,
        "question_latency_range_seconds": (
            [min(latencies), max(latencies)] if latencies else [0.0, 0.0]
        ),
        "outcome_change_count": outcome_change_count,
        "outcome_comparison_count": outcome_comparison_count,
        "outcome_change_rate": (
            outcome_change_count / outcome_comparison_count
            if outcome_comparison_count else 0.0
        ),
        "outcome_changes": outcomes,
    }


def retrieval_metrics(retrieved, relevant_chunks, k):
    selected = retrieved[:k]
    keys = [(item["source"], item["chunk_index"]) for item in selected]
    found = set(keys) & set(relevant_chunks)
    precision = len(found) / len(keys) if keys else 0.0
    recall = len(found) / len(relevant_chunks) if relevant_chunks else 0.0
    reciprocal_rank = next(
        (1 / rank for rank, key in enumerate(keys, start=1) if key in relevant_chunks),
        0.0,
    )
    return {"precision": precision, "recall": recall, "mrr": reciprocal_rank}


def run_retrieval_cases(collection, cases, k=3, threshold=0.30):
    rows = []
    for test in cases:
        retrieved = retrieve_chunks(
            test["question"],
            collection,
            k=k,
            similarity_threshold=threshold,
        )
        rows.append({
            "question": test["question"],
            **retrieval_metrics(retrieved, test["relevant_chunks"], k),
        })
    count = len(rows)
    return {
        "precision": sum(row["precision"] for row in rows) / count if count else 0.0,
        "recall": sum(row["recall"] for row in rows) / count if count else 0.0,
        "mrr": sum(row["mrr"] for row in rows) / count if count else 0.0,
        "results": rows,
    }
