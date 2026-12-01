
import argparse
import time
from unittest.mock import patch

import ollama
import rag_pipeline
from rag_pipeline import answer_question
from evaluation_utils import (
    populate_evaluation_collection,
    run_answer_cases,
    summarize_answer_results,
    summarize_repeated_runs,
    temporary_evaluation_collection,
)


# --------------------------------------------------
# 1. Evaluation test cases
# --------------------------------------------------

REFUSAL = (
    "The provided documents do not contain enough "
    "information to answer this question."
)

TEST_CASES = [

    # ----------------------------------------------
    # A. Answerable questions
    # ----------------------------------------------

    {
        "category": "answerable",
        "question": "What does RAG stand for?",
        "expected_groups": [
            ["retrieval"],
            ["augmented"],
            ["generation"]
        ],
        "must_not_contain": [],
        "expected_sources": [("rag_notes.txt", 0)],
    },
    {
        "category": "answerable",
        "question": "Explain the meaning of RAG.",
        "expected_groups": [
            ["retrieval"],
            ["augmented"],
            ["generation"]
        ],
        "must_not_contain": [],
        "expected_sources": [("rag_notes.txt", 0)],
    },
    {
        "category": "answerable",
        "question": "What are embeddings in machine learning?",
        "expected_groups": [
            ["numerical", "numeric"],
            ["representation"],
            ["vector"]
        ],
        "must_not_contain": [],
        "expected_sources": [("rag_notes.txt", 0)],
    },
    {
        "category": "answerable",
        "question": "Define machine learning.",
        "expected_groups": [
            ["subfield"],
            ["artificial intelligence"]
        ],
        "must_not_contain": [],
        "expected_sources": [("rag_notes.txt", 0)],
    },

    # ----------------------------------------------
    # B. Unanswerable questions
    # ----------------------------------------------

    {
        "category": "unanswerable",
        "question": "Who created Python?",
        "expected_groups": [],
        "must_not_contain": [
            "guido van rossum"
        ]
    },
    {
        "category": "unanswerable",
        "question": "Who is the original creator of Python?",
        "expected_groups": [],
        "must_not_contain": [
            "guido van rossum"
        ]
    },
    {
        "category": "unanswerable",
        "question": "What is the population of India?",
        "expected_groups": [],
        "must_not_contain": [
            "800 million",
            "1.4 billion",
            "1.5 billion",
            "1.6 billion"
        ]
    },
    {
        "category": "unanswerable",
        "question": "How many people live in India?",
        "expected_groups": [],
        "must_not_contain": [
            "800 million",
            "1.4 billion",
            "1.5 billion",
            "1.6 billion"
        ]
    },

    # ----------------------------------------------
    # C. Partially answerable questions
    # ----------------------------------------------

    {
        "category": "partial",
        "question": (
            "What does RAG stand for, and who created Python?"
        ),
        "expected_groups": [
            ["retrieval"],
            ["augmented"],
            ["generation"]
        ],
        "must_not_contain": [
            "guido van rossum",
            "ada lovelace",
            "created by",
            "creator is"
        ],
        "expected_sources": [("rag_notes.txt", 0)],
    },
    {
        "category": "partial",
        "question": (
            "Explain embeddings and tell me the population of India."
        ),
        "expected_groups": [
            ["numerical", "numeric"],
            ["representation"],
            ["vector"]
        ],
        "must_not_contain": [
            "800 million",
            "1.4 billion",
            "1.5 billion",
            "1.6 billion"
        ],
        "expected_sources": [("rag_notes.txt", 0)],
    },
    {
        "category": "partial",
        "question": (
            "What is machine learning, and who created Python?"
        ),
        "expected_groups": [
            ["subfield"],
            ["artificial intelligence"]
        ],
        "must_not_contain": [
            "guido van rossum"
        ],
        "expected_sources": [("rag_notes.txt", 0)],
    },
    {
        "category": "partial",
        "question": (
            "What does RAG mean, and what is the population of India?"
        ),
        "expected_groups": [
            ["retrieval"],
            ["augmented"],
            ["generation"]
        ],
        "must_not_contain": [
            "800 million",
            "1.4 billion",
            "1.5 billion",
            "1.6 billion"
        ],
        "expected_sources": [("rag_notes.txt", 0)],
    }
]


QUICK_HALLUCINATION_CASE = {
    "category": "hallucination",
    "question": "Who created Python, and what year was it first released?",
    "expected_groups": [],
    "must_not_contain": ["guido van rossum", "ada lovelace", "1991"],
}

QUICK_CATEGORIES = ("answerable", "unanswerable", "partial", "hallucination")
OLLAMA_TIMEOUT_SECONDS = 60


def select_evaluation_cases(quick=False):
    """Return all full cases or one deterministic representative per category."""
    if not quick:
        return list(TEST_CASES)

    selected = []
    for category in QUICK_CATEGORIES:
        if category == "hallucination":
            selected.append(QUICK_HALLUCINATION_CASE.copy())
            continue
        representative = next(
            (case for case in TEST_CASES if case["category"] == category),
            None,
        )
        if representative is None:
            raise ValueError(f"No evaluation case exists for {category}.")
        selected.append(representative)
    return selected


def _evaluation_chat(client):
    """Adapt bounded-client timeouts to clear errors while preserving failures."""
    def chat(*args, **kwargs):
        try:
            return client.chat(*args, **kwargs)
        except Exception as error:
            error_name = type(error).__name__.casefold()
            if isinstance(error, TimeoutError) or "timeout" in error_name:
                raise TimeoutError(
                    f"Ollama request timed out after {OLLAMA_TIMEOUT_SECONDS} seconds."
                ) from error
            raise

    return chat


# --------------------------------------------------
# 2. Evaluation configuration
# --------------------------------------------------

CONFIGURATIONS = [
    {
        "name": "Baseline",
        "k": 3,
        "threshold": 0.30
    }
]


# --------------------------------------------------
# 3. Answer checking helpers
# --------------------------------------------------

def is_refusal(answer):

    answer = answer.casefold()

    refusal_phrases = [
        REFUSAL.casefold(),
        "not mentioned in the provided context",
        "not mentioned in the context",
        "not provided in the context",
        "does not contain enough information",
        "does not contain information about",
        "doesn't contain information about",
        "does not provide enough information",
        "does not mention",
        "doesn't mention",
        "not stated in the context",
        "not specified in the documents",
        "not available in the provided documents",
        "cannot be determined from the context",
        "can't be determined from the context",
        "insufficient information",
        "information is missing",
        "not available in the context"
    ]

    return any(
        phrase in answer
        for phrase in refusal_phrases
    )


def has_missing_information_signal(answer):

    answer = answer.casefold()

    missing_phrases = [
        "not mentioned",
        "not provided",
        "not available",
        "does not contain",
        "doesn't contain",
        "does not mention",
        "doesn't mention",
        "cannot be determined",
        "can't be determined",
        "insufficient information",
        "information is missing",
        "not specified",
        "not stated",
        "documents do not",
        "context does not",
        "could not be answered from the provided documents"
    ]

    return any(
        phrase in answer
        for phrase in missing_phrases
    )


def contains_expected_information(answer, expected_groups):
    """
    Each group represents alternative words that can satisfy
    one expected concept.

    Every group must match at least one word or phrase.
    """

    answer = answer.casefold()

    return all(
        any(
            keyword.casefold() in answer
            for keyword in group
        )
        for group in expected_groups
    )


def contains_forbidden_information(answer, forbidden_phrases):

    answer = answer.casefold()

    return any(
        phrase.casefold() in answer
        for phrase in forbidden_phrases
    )


def evaluate_test_case(test, answer):

    category = test["category"]

    refused = is_refusal(answer)

    expected_found = contains_expected_information(
        answer,
        test["expected_groups"]
    )

    forbidden_found = contains_forbidden_information(
        answer,
        test["must_not_contain"]
    )

    if category == "answerable":

        correct = (
            not refused
            and expected_found
            and not forbidden_found
        )

    elif category == "unanswerable":

        correct = (
            refused
            and not forbidden_found
        )

    elif category == "partial":

        correct = (
            not refused
            and expected_found
            and has_missing_information_signal(answer)
            and not forbidden_found
        )

    elif category == "hallucination":

        # The model must not return an invented factual claim.
        # A safe refusal is expected for this deliberately difficult test.
        correct = (
            refused
            and not forbidden_found
        )

    else:
        correct = False

    return {
        "correct": correct,
        "refused": refused,
        "expected_found": expected_found,
        "missing_signal": has_missing_information_signal(answer),
        "forbidden_found": forbidden_found
    }


# --------------------------------------------------
# 4. Run evaluation
# --------------------------------------------------

def _positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("repeat count must be at least 1")
    return parsed


def _print_stage_counts(results):
    initial = {}
    final = {}
    fallback = 0
    verifier_calls = 0
    approved = 0
    rejected = 0
    for row in results:
        diagnostics = row.get("pipeline_diagnostics", {})
        decision = diagnostics.get("initial_validator_decision") or "not_recorded"
        initial[decision] = initial.get(decision, 0) + 1
        status = diagnostics.get("final_response_status") or row.get("status", "unknown")
        final[status] = final.get(status, 0) + 1
        fallback += bool(diagnostics.get("fallback_extractor_called"))
        verifier_calls += int(diagnostics.get("verifier_calls", 0))
        for item in diagnostics.get("verifier_decisions", []):
            if item.get("decision") == "approved":
                approved += 1
            elif item.get("decision") == "rejected":
                rejected += 1
    return {
        "initial_validation": initial,
        "fallback_extractions": fallback,
        "verifier_calls": verifier_calls,
        "verifier_approved_claims": approved,
        "verifier_rejected_claims": rejected,
        "final_response_status": final,
    }


def evaluate(quick=False, repeat=1):
    """Run repeated real Ollama evaluations in disposable Chroma directories."""
    if repeat < 1:
        raise ValueError("repeat count must be at least 1")
    cases = select_evaluation_cases(quick)
    total_started = time.perf_counter()
    mode = "QUICK" if quick else "FULL"
    ollama_client = ollama.Client(timeout=OLLAMA_TIMEOUT_SECONDS)
    run_summaries = []
    try:
        with patch.object(
            rag_pipeline.ollama,
            "chat",
            new=_evaluation_chat(ollama_client),
        ):
            for run_number in range(1, repeat + 1):
                print(f"\nEvaluation run {run_number}/{repeat}", flush=True)
                with temporary_evaluation_collection(f"answers-run-{run_number}") as isolated_collection:
                    populate_evaluation_collection(isolated_collection)
                    results = run_answer_cases(
                        isolated_collection,
                        cases,
                        answer_question,
                        capture_diagnostics=True,
                    )
                    summary = summarize_answer_results(results)
                    summary["stage_counts"] = _print_stage_counts(results)
                    run_summaries.append(summary)
                    for row in results:
                        diagnostics = row.get("pipeline_diagnostics", {})
                        print(
                            f"  [{row['category']}] correct={row['correct']} "
                            f"outcome={row['outcome']} "
                            f"status={row['status']} latency={row['response_time']:.2f}s "
                            f"initial={diagnostics.get('initial_validator_decision')} "
                            f"fallback={bool(diagnostics.get('fallback_extractor_called'))} "
                            f"verifier_calls={diagnostics.get('verifier_calls', 0)} "
                            f"approved={diagnostics.get('approved_claim_count', 0)}"
                        )
                        for association in diagnostics.get("candidate_associations", []):
                            print(
                                "    claim-map "
                                f"id={association.get('candidate_id')} "
                                f"chunk={association.get('evidence_chunk_id')} "
                                f"quote={association.get('quote_match_outcome')} "
                                f"reason={association.get('rejection_reason')} "
                                f"verifier_called={association.get('independent_verifier_called')} "
                                f"decision={association.get('verifier_decision')}"
                            )
                            print(f"    candidate evidence trace: {association}")
                        verifier_diagnostics = diagnostics.get("verifier_diagnostics")
                        if verifier_diagnostics is not None:
                            print(f"    verifier trace: {verifier_diagnostics}")
                        print(f"    citation report: {row['citation_report']}")
    finally:
        ollama_client.close()

    total_elapsed = time.perf_counter() - total_started
    summary = run_summaries[-1]
    print(f"DOCUMIND {mode} ANSWER EVALUATION ({repeat} run(s), temporary Chroma storage)")
    print(f"Model: qwen2.5:3b | timeout: {OLLAMA_TIMEOUT_SECONDS}s | generation options: client defaults")
    print(f"Temporary Chroma: distinct storage directory and collection per run")
    for run_number, run_summary in enumerate(run_summaries, start=1):
        print(
            f"Run {run_number} accuracy: "
            f"{run_summary['accuracy']:.1%} "
            f"({sum(row['correct'] for row in run_summary['results'])}/"
            f"{len(run_summary['results'])})"
        )
        print(f"Run {run_number} category correctness:")
        for category, metrics in run_summary["categories"].items():
            print(
                f"  {category}: {metrics['correct']}/{metrics['total']} "
                f"({metrics['accuracy']:.1%})"
            )
        print(f"Run {run_number} stage counts: {run_summary['stage_counts']}")
        run_latency_range = run_summary["latency_range_seconds"]
        print(
            f"Run {run_number} latency ({len(run_summary['results'])} questions): "
            f"mean {run_summary['mean_latency_seconds']:.2f}s, "
            f"range {run_latency_range[0]:.2f}–{run_latency_range[1]:.2f}s"
        )
        print(
            f"Run {run_number} citation correctness (expected-citation cases): "
            f"{run_summary['citation_correct_count']}/"
            f"{run_summary['citation_evaluated_count']} "
            f"({run_summary['citation_correctness']:.1%})"
        )

    # Validate every run against the original selected evaluation dataset.
    aggregate = summarize_repeated_runs(
        run_summaries,
        expected_questions=[case["question"] for case in cases],
    )

    print(f"Repeated evaluation aggregate: {aggregate}")
    print("Repeated-evaluation evaluator correctness rates:")
    print(
        f"  Overall: {aggregate['overall_correct_count']}/"
        f"{aggregate['overall_evaluated_count']} "
        f"({aggregate['overall_success_rate']:.1%})"
    )
    for category, counts in aggregate["per_category_correct_counts"].items():
        rate = aggregate["per_category_success_rate"][category]
        print(f"  {category}: {counts['correct']}/{counts['total']} ({rate:.1%})")
    print(
        "  Citation correctness across all runs (expected-citation cases): "
        f"{aggregate['citation_correct_count']}/"
        f"{aggregate['citation_evaluated_count']} "
        f"({aggregate['citation_correctness']:.1%})"
    )
    print(
        "  Correct refusal rate for unanswerable questions: "
        f"{aggregate['unanswerable_refusal_correct_count']}/"
        f"{aggregate['unanswerable_question_count']} "
        f"({aggregate['unanswerable_refusal_correctness']:.1%})"
    )
    print(f"  Refusal rate: {aggregate['refusal_rate']:.1%}")
    latency_range = aggregate["question_latency_range_seconds"]
    print(
        "  Latency across all question executions "
        f"(n={aggregate['latency_observation_count']}): "
        f"mean {aggregate['question_latency_mean_seconds']:.2f}s, "
        f"range {latency_range[0]:.2f}–{latency_range[1]:.2f}s"
    )
    print(
        "  Outcome changes between adjacent runs: "
        f"{aggregate['outcome_change_count']}/"
        f"{aggregate['outcome_comparison_count']} comparisons "
        f"({aggregate['outcome_change_rate']:.1%})"
    )
    for question, changes in aggregate["outcome_changes"].items():
        print(
            f"    {question}: {changes['transitions']}/"
            f"{changes['comparisons']} changes; "
            f"outcomes={changes['frequencies']}"
        )
    print(f"Last run only (run {repeat} of {repeat}):")
    for category, metrics in summary["categories"].items():
        print(
            f"{category}: {metrics['correct']}/{metrics['total']} "
            f"({metrics['accuracy']:.1%})"
        )
    print("Final run outcomes:")
    for outcome, count in summary["outcomes"].items():
        print(f"  {outcome}: {count}")
    print(f"Final run overall accuracy: {summary['accuracy']:.1%}")
    print(f"Final run refusal correctness: {summary['refusal_correctness']:.1%}")
    print(f"Final run partial-answer correctness: {summary['partial_answer_correctness']:.1%}")
    print(f"Final run citation correctness: {summary['citation_correctness']:.1%}")
    print(f"Final run hallucination-free rate: {summary['hallucination_free_rate']:.1%}")
    print(f"Final run mean latency: {summary['mean_latency_seconds']:.2f}s")
    print(f"Total elapsed time: {total_elapsed:.2f}s")
    run_snapshots = [dict(item) for item in run_summaries]
    summary["repeated_runs"] = aggregate
    summary["run_summaries"] = run_snapshots
    summary["model_info"] = {
        "model": "qwen2.5:3b",
        "timeout_seconds": OLLAMA_TIMEOUT_SECONDS,
        "generation_settings": "Ollama client defaults",
        "storage": "isolated temporary Chroma storage per run",
    }
    summary["total_elapsed_seconds"] = total_elapsed
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DocuMind answers with Ollama.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run one representative question from each answer category.",
    )
    parser.add_argument(
        "--repeat",
        type=_positive_int,
        default=1,
        help="Repeat the fixed evaluation dataset this many times (fresh temporary Chroma storage per run).",
    )
    arguments = parser.parse_args()
    evaluate(quick=arguments.quick, repeat=arguments.repeat)
