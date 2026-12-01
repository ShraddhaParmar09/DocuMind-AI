
import os
import unittest
from unittest.mock import Mock, patch

from evaluation_utils import (
    EVALUATION_DOCUMENTS,
    citation_is_correct,
    citation_report,
    evaluate_answer_case,
    expected_groups_found,
    retrieval_metrics,
    run_answer_cases,
    summarize_answer_results,
    summarize_repeated_runs,
    temporary_evaluation_collection,
)
from rag_pipeline import index_document
from rag_test_support import InMemoryCollection
from evaluate_answers import (
    QUICK_CATEGORIES,
    TEST_CASES,
    _evaluation_chat,
    select_evaluation_cases,
)


class EvaluationMetricsTests(unittest.TestCase):
    def test_existing_citation_identity_and_claim_behavior_is_unchanged(self):
        case = {
            "expected_sources": [("rag_notes.txt", 0)],
            "expected_groups": [["retrieval"], ["augmented"], ["generation"]],
        }
        self.assertTrue(citation_is_correct(case, [{
            "source": "rag_notes.txt",
            "chunk_index": 0,
            "page_number": 999,
            "supports_claims": ["Retrieval Augmented Generation means RAG."],
        }]))
        self.assertFalse(citation_is_correct(case, [{
            "source": "different.txt",
            "chunk_index": 0,
            "supports_claims": ["Retrieval Augmented Generation means RAG."],
        }]))

    def test_quick_mode_selects_one_case_from_each_required_category(self):
        selected = select_evaluation_cases(quick=True)
        self.assertEqual([case["category"] for case in selected], list(QUICK_CATEGORIES))
        self.assertEqual(len(selected), 4)

    def test_full_mode_retains_all_twelve_cases(self):
        selected = select_evaluation_cases(quick=False)
        self.assertEqual(len(selected), 12)
        self.assertEqual(selected, TEST_CASES)

    def test_evaluation_timeout_is_clear_and_later_questions_continue(self):
        class ReadTimeout(Exception):
            pass

        client = Mock()
        client.chat.side_effect = ReadTimeout()
        with self.assertRaisesRegex(TimeoutError, "timed out after 60 seconds"):
            _evaluation_chat(client)(model="qwen2.5:3b", messages=[])

        cases = [
            {"category": "answerable", "question": "first", "expected_groups": [], "must_not_contain": []},
            {"category": "unanswerable", "question": "second", "expected_groups": [], "must_not_contain": []},
        ]
        answer = {
            "answer": "The provided documents do not contain enough information to answer this question.",
            "status": "insufficient_evidence",
            "sources": [],
        }
        answer_question = Mock(side_effect=[TimeoutError("Ollama request timed out"), answer])
        rows = run_answer_cases(object(), cases, answer_question)
        self.assertEqual([row["outcome"] for row in rows], ["timeout", "refusal"])
        self.assertEqual(answer_question.call_count, 2)

    def test_evaluation_collection_uses_temporary_path_and_closes_client(self):
        client = Mock()
        collection = object()
        with patch(
            "evaluation_utils.create_client_collection",
            return_value=(client, collection),
        ) as create:
            with temporary_evaluation_collection("unit") as isolated:
                self.assertIs(isolated._collection, collection)
                database_path = create.call_args.kwargs["path"]
                self.assertTrue(os.path.basename(database_path).startswith("documind-unit-"))
                self.assertTrue(os.path.isdir(database_path))
                self.assertEqual(create.call_args.kwargs["name"], "documind_unit")
            client.close.assert_called_once_with()
            self.assertFalse(os.path.exists(database_path))

    def test_evaluation_collection_closes_and_cleans_up_after_exception(self):
        client = Mock()
        collection = object()
        with patch(
            "evaluation_utils.create_client_collection",
            return_value=(client, collection),
        ) as create:
            with self.assertRaisesRegex(RuntimeError, "simulated evaluation failure"):
                with temporary_evaluation_collection("exception") as isolated:
                    database_path = create.call_args.kwargs["path"]
                    self.assertTrue(os.path.isdir(database_path))
                    raise RuntimeError("simulated evaluation failure")
            client.close.assert_called_once_with()
            self.assertFalse(os.path.exists(database_path))
            self.assertIsNone(isolated._collection)

    def test_answerable_partial_refusal_and_citation_metrics_are_separate(self):
        answerable_case = {
            "category": "answerable",
            "question": "What does RAG stand for?",
            "expected_groups": [["retrieval"], ["augmented"], ["generation"]],
            "must_not_contain": ["guido van rossum"],
            "expected_sources": [("rag_notes.txt", 0)],
        }
        answer_result = {
            "answer": "RAG stands for Retrieval-Augmented Generation.",
            "status": "ok",
            "sources": [{
                "source": "rag_notes.txt",
                "chunk_index": 0,
                "supports_claims": ["RAG stands for Retrieval-Augmented Generation."],
            }],
        }
        row = evaluate_answer_case(answerable_case, answer_result, 0.25)
        self.assertTrue(row["correct"])
        self.assertTrue(row["citation_correct"])
        self.assertTrue(row["refusal_correct"])
        self.assertEqual(row["response_time"], 0.25)

        partial_case = {
            "category": "partial",
            "question": "What is RAG and who created Python?",
            "expected_groups": [["retrieval"], ["augmented"], ["generation"]],
            "must_not_contain": ["guido van rossum"],
            "expected_sources": [("rag_notes.txt", 0)],
        }
        partial_result = {
            **answer_result,
            "answer": answer_result["answer"] + "\n\nSome parts of your question could not be answered from the provided documents.",
        }
        partial_row = evaluate_answer_case(partial_case, partial_result, 0.5)
        self.assertTrue(partial_row["partial_correct"])

        refusal_row = evaluate_answer_case(
            {"category": "unanswerable", "question": "Unknown?", "expected_groups": [], "must_not_contain": []},
            {"answer": "The provided documents do not contain enough information to answer this question.",
             "status": "insufficient_evidence", "sources": []},
            0.1,
        )
        self.assertTrue(refusal_row["refusal_correct"])

        summary = summarize_answer_results([row, partial_row, refusal_row])
        self.assertEqual(summary["categories"]["answerable"]["total"], 1)
        self.assertEqual(summary["categories"]["partial"]["correct"], 1)
        self.assertEqual(summary["categories"]["unanswerable"]["correct"], 1)
        self.assertAlmostEqual(summary["mean_latency_seconds"], (0.25 + 0.5 + 0.1) / 3)

    def test_retrieval_metrics_calculate_precision_recall_and_mrr(self):
        retrieved = [
            {"source": "a.txt", "chunk_index": 0},
            {"source": "b.txt", "chunk_index": 1},
            {"source": "c.txt", "chunk_index": 0},
        ]
        scores = retrieval_metrics(
            retrieved,
            {("b.txt", 1), ("c.txt", 3)},
            k=2,
        )
        self.assertEqual(scores["precision"], 0.5)
        self.assertEqual(scores["recall"], 0.5)
        self.assertEqual(scores["mrr"], 0.5)

    def test_citation_report_pass_and_failure_reasons(self):
        case = {
            "expected_sources": [("rag_notes.txt", 0)],
            "expected_groups": [["retrieval"], ["generation"]],
        }
        good_source = {
            "source": "rag_notes.txt",
            "chunk_index": 0,
            "supports_claims": ["Retrieval augmented generation retrieves relevant information."],
        }
        self.assertEqual(
            citation_report(case, [good_source])["diagnostic_reason"],
            "matched_expected_source_and_concepts",
        )
        self.assertEqual(
            citation_report(case, [{**good_source, "source": "other.txt"}])["diagnostic_reason"],
            "expected_source_chunk_missing",
        )
        wrong_concept = {**good_source, "supports_claims": ["Retrieval finds relevant content."]}
        report = citation_report(case, [wrong_concept])
        self.assertEqual(report["diagnostic_reason"], "expected_concept_group_missing")
        self.assertFalse(report["citation_metric_result"])

    def test_citation_report_no_expected_citations(self):
        report = citation_report({"expected_groups": []}, [])
        self.assertIsNone(report["citation_metric_result"])
        self.assertEqual(report["diagnostic_reason"], "no_expected_citation")

    def test_repeated_run_aggregation_measures_success_latency_and_variability(self):
        first = {
            "citation_correctness": 1.0,
            "results": [{
                "question": "Q1", "category": "answerable", "correct": True,
                "outcome": "successful_answer", "response_time": 1.0,
            }],
        }
        second = {
            "citation_correctness": 0.0,
            "results": [{
                "question": "Q1", "category": "answerable", "correct": False,
                "outcome": "refusal", "response_time": 3.0,
            }],
        }
        aggregate = summarize_repeated_runs([first, second])
        self.assertEqual(aggregate["runs"], 2)
        self.assertEqual(aggregate["per_question_success_rate"]["Q1"], 0.5)
        self.assertEqual(aggregate["per_category_success_rate"]["answerable"], 0.5)
        self.assertEqual(aggregate["overall_success_rate"], 0.5)
        self.assertEqual(aggregate["refusal_rate"], 0.5)
        self.assertEqual(aggregate["citation_correctness_per_run"], [1.0, 0.0])
        self.assertEqual(aggregate["question_latency_mean_seconds"], 2.0)
        self.assertEqual(aggregate["question_latency_range_seconds"], [1.0, 3.0])
        self.assertTrue(aggregate["outcome_changes"]["Q1"]["changed_between_runs"])
        self.assertEqual(aggregate["outcome_changes"]["Q1"]["transitions"], 1)

    def test_repeated_summary_reconciles_all_detailed_execution_records(self):
        run_rows = [
            [
                {
                    "question": "Answerable Q",
                    "category": "answerable",
                    "correct": True,
                    "refusal_correct": True,
                    "partial_correct": None,
                    "citation_correct": True,
                    "hallucination_free": True,
                    "response_time": 1.0,
                    "outcome": "successful_answer",
                },
                {
                    "question": "Unanswerable Q",
                    "category": "unanswerable",
                    "correct": True,
                    "refusal_correct": True,
                    "partial_correct": None,
                    "citation_correct": None,
                    "hallucination_free": True,
                    "response_time": 4.0,
                    "outcome": "refusal",
                },
            ],
            [
                {
                    "question": "Answerable Q",
                    "category": "answerable",
                    "correct": False,
                    "refusal_correct": True,
                    "partial_correct": None,
                    "citation_correct": False,
                    "hallucination_free": False,
                    "response_time": 2.0,
                    "outcome": "successful_answer",
                },
                {
                    "question": "Unanswerable Q",
                    "category": "unanswerable",
                    "correct": False,
                    "refusal_correct": True,
                    "partial_correct": None,
                    "citation_correct": None,
                    "hallucination_free": True,
                    "response_time": 5.0,
                    "outcome": "refusal",
                },
            ],
            [
                {
                    "question": "Answerable Q",
                    "category": "answerable",
                    "correct": True,
                    "refusal_correct": True,
                    "partial_correct": None,
                    "citation_correct": True,
                    "hallucination_free": True,
                    "response_time": 3.0,
                    "outcome": "successful_answer",
                },
                {
                    "question": "Unanswerable Q",
                    "category": "unanswerable",
                    "correct": False,
                    "refusal_correct": False,
                    "partial_correct": None,
                    "citation_correct": None,
                    "hallucination_free": False,
                    "response_time": 6.0,
                    "outcome": "ollama_error",
                },
            ],
        ]
        run_summaries = [summarize_answer_results(rows) for rows in run_rows]

        aggregate = summarize_repeated_runs(run_summaries)

        self.assertEqual(aggregate["runs"], 3)
        self.assertEqual(aggregate["overall_correct_count"], 3)
        self.assertEqual(aggregate["overall_evaluated_count"], 6)
        self.assertEqual(aggregate["overall_success_rate"], 0.5)
        self.assertEqual(
            aggregate["per_category_correct_counts"],
            {
                "answerable": {"correct": 2, "total": 3},
                "unanswerable": {"correct": 1, "total": 3},
            },
        )
        self.assertEqual(
            sum(counts["correct"] for counts in aggregate["per_category_correct_counts"].values()),
            aggregate["overall_correct_count"],
        )
        self.assertEqual(
            sum(counts["total"] for counts in aggregate["per_category_correct_counts"].values()),
            aggregate["overall_evaluated_count"],
        )
        self.assertEqual(aggregate["per_question_success_rate"]["Answerable Q"], 2 / 3)
        self.assertEqual(aggregate["per_question_success_rate"]["Unanswerable Q"], 1 / 3)
        self.assertEqual(aggregate["unanswerable_refusal_correct_count"], 2)
        self.assertEqual(aggregate["unanswerable_question_count"], 3)
        self.assertAlmostEqual(aggregate["unanswerable_refusal_correctness"], 2 / 3)
        self.assertEqual(aggregate["citation_correct_counts_per_run"], [
            {"correct": 1, "evaluated": 1},
            {"correct": 0, "evaluated": 1},
            {"correct": 1, "evaluated": 1},
        ])
        self.assertEqual(aggregate["citation_correct_count"], 2)
        self.assertEqual(aggregate["citation_evaluated_count"], 3)
        self.assertAlmostEqual(aggregate["citation_correctness"], 2 / 3)
        self.assertEqual(aggregate["latency_observation_count"], 6)
        self.assertAlmostEqual(aggregate["question_latency_mean_seconds"], 3.5)
        self.assertEqual(aggregate["question_latency_range_seconds"], [1.0, 6.0])
        self.assertEqual(aggregate["outcome_change_count"], 1)
        self.assertEqual(aggregate["outcome_comparison_count"], 4)
        self.assertEqual(aggregate["outcome_change_rate"], 0.25)
        self.assertEqual(
            aggregate["outcome_changes"]["Unanswerable Q"]["transitions"], 1
        )
        self.assertEqual(
            aggregate["outcome_changes"]["Unanswerable Q"]["comparisons"], 2
        )

    def test_repeated_runs_reject_duplicate_questions(self):
        row = {
            "question": "Q1",
            "category": "answerable",
            "correct": True,
            "outcome": "successful_answer",
            "response_time": 1.0,
        }

        with self.assertRaisesRegex(ValueError, "duplicate question"):
            summarize_repeated_runs([
                {"results": [row, row]}
            ])

    def test_repeated_runs_reject_missing_questions(self):
        q1 = {
            "question": "Q1",
            "category": "answerable",
            "correct": True,
            "outcome": "successful_answer",
            "response_time": 1.0,
        }
        q2 = {
            "question": "Q2",
            "category": "unanswerable",
            "correct": True,
            "outcome": "refusal",
            "response_time": 1.0,
        }

        with self.assertRaisesRegex(ValueError, "inconsistent question coverage"):
            summarize_repeated_runs([
                {"results": [q1, q2]},
                {"results": [q1]},
            ])

    def test_repeated_runs_reject_questions_missing_from_every_run(self):
        q1 = {
            "question": "Q1",
            "category": "answerable",
            "correct": True,
            "outcome": "successful_answer",
            "response_time": 1.0,
        }

        run_summaries = [
            {"results": [q1]},
            {"results": [q1]},
        ]

        with self.assertRaisesRegex(
            ValueError, "inconsistent question coverage"
        ):
            summarize_repeated_runs(
                run_summaries,
                expected_questions=["Q1", "Q2"],
            )

    def test_repeated_runs_reject_category_mismatch(self):
        first = {
            "question": "Q1",
            "category": "answerable",
            "correct": True,
            "outcome": "successful_answer",
            "response_time": 1.0,
        }
        second = {
            **first,
            "category": "partial",
        }

        with self.assertRaisesRegex(ValueError, "inconsistent categories"):
            summarize_repeated_runs([
                {"results": [first]},
                {"results": [second]},
            ])

    def test_embeddings_evaluation_fixture_has_sufficient_evidence_in_expected_chunk(self):
        embeddings_case = next(
            case for case in TEST_CASES
            if case["question"] == "What are embeddings in machine learning?"
        )
        collection = InMemoryCollection()
        index_document(
            content=EVALUATION_DOCUMENTS["rag_notes.txt"],
            source_name="rag_notes.txt",
            source_id="evaluation/rag_notes.txt",
            target_collection=collection,
        )
        indexed = collection.get(
            where={"source_path": "evaluation/rag_notes.txt"},
            include=["documents", "metadatas"],
        )
        self.assertEqual(len(indexed["documents"]), 1)
        chunk_text = indexed["documents"][0]
        chunk_meta = indexed["metadatas"][0]
        self.assertEqual(
            (chunk_meta["source"], chunk_meta["chunk_index"]),
            embeddings_case["expected_sources"][0],
        )
        self.assertIn("machine learning", chunk_text.casefold())
        self.assertTrue(
            expected_groups_found(chunk_text, embeddings_case["expected_groups"])
        )
        self.assertTrue(
            citation_is_correct(
                embeddings_case,
                [{
                    "source": chunk_meta["source"],
                    "chunk_index": chunk_meta["chunk_index"],
                    "supports_claims": [chunk_text],
                }],
            )
        )


if __name__ == "__main__":
    unittest.main()
