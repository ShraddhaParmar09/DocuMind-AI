"""Phase 3 regression tests for partial-answer recovery, diagnostics, and prompts."""

from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import rag_pipeline as pipeline


class FakeCollection:
    def count(self):
        return 2


class Phase3RegressionTests(unittest.TestCase):
    def setUp(self):
        self.collection = FakeCollection()
        self.chunk_a = {
            "id": "chunk-a",
            "source": "rag_notes.txt",
            "source_path": "rag_notes.txt",
            "chunk_index": 0,
            "page_number": None,
            "text": "RAG stands for Retrieval-Augmented Generation.",
            "similarity": 0.92,
        }
        self.chunk_b = {
            "id": "chunk-b",
            "source": "ml_notes.txt",
            "source_path": "ml_notes.txt",
            "chunk_index": 0,
            "page_number": None,
            "text": "In machine learning, embeddings are numerical vector representations of text.",
            "similarity": 0.88,
        }

    @staticmethod
    def _response(content):
        return {"message": {"content": content}}

    @classmethod
    def _claims_response(cls, decision, claims, missing_aspects=None, reason="ok"):
        return cls._response(json.dumps({
            "decision": decision,
            "reason": reason,
            "claims": claims,
            "missing_aspects": missing_aspects or [],
        }))

    @classmethod
    def _verifier_response(cls, checks):
        return cls._response(json.dumps({"checks": checks}))

    def test_recovers_second_supported_subpart_when_first_claim_already_maps(self):
        question = "What does RAG stand for, and what are embeddings in machine learning?"
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        claim_b = "In machine learning, embeddings are numerical vector representations of text."
        generated = f"{claim_a} Information about embeddings was not found."

        initial_validator = self._claims_response(
            "partial",
            [{
                "claim": claim_a,
                "evidence_id": "E1",
                "evidence_quote": claim_a,
            }],
            missing_aspects=["What are embeddings in machine learning?"],
            reason="Only the RAG definition was answered.",
        )
        fallback = self._claims_response(
            "supported",
            [
                {
                    "claim": claim_a,
                    "evidence_id": "E1",
                    "evidence_quote": claim_a,
                },
                {
                    "claim": claim_b,
                    "evidence_id": "E2",
                    "evidence_quote": claim_b,
                },
            ],
            missing_aspects=[],
            reason="Both parts are supported in the retrieved evidence.",
        )

        def fake_chat(*, model, messages, format=None):
            prompt = messages[0]["content"]
            if "Answer the user's question using ONLY the document context below." in prompt:
                return self._response(generated)
            if "You are a strict evidence-based validator for DocuMind AI." in prompt:
                return initial_validator
            if "You are a document evidence extraction assistant." in prompt:
                return fallback
            if "You are an independent claim-to-evidence verifier." in prompt:
                return self._verifier_response([
                    {"claim_id": "C1", "evidence_id": "E1", "supported": True},
                    {"claim_id": "C2", "evidence_id": "E2", "supported": True},
                ])
            raise AssertionError(f"Unexpected prompt: {prompt}")

        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk_a, self.chunk_b]
        ), patch.object(pipeline.ollama, "chat", side_effect=fake_chat):
            result = pipeline.answer_question(
                question,
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertTrue(details["fallback_extractor_called"])
        self.assertEqual(result["status"], "ok")
        self.assertIn(claim_a, result["answer"])
        self.assertIn(claim_b, result["answer"])
        self.assertEqual(details["verifier_calls"], 1)
        self.assertEqual(
            details["verifier_diagnostics"]["candidate_ids_expected"],
            ["C1", "C2"],
        )
        self.assertEqual(
            details["verifier_diagnostics"]["final_candidate_decisions"],
            {"C1": "approved", "C2": "approved"},
        )
        self.assertEqual(
            [(src["id"], src["supports_claims"]) for src in result["sources"]],
            [
                ("chunk-a", [claim_a]),
                ("chunk-b", [claim_b]),
            ],
        )

    def test_unsupported_second_claim_is_rejected_when_first_claim_maps(self):
        question = "What does RAG stand for, and how are embeddings trained?"
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        unsupported_b = "Embeddings are trained only on images."
        generated = f"{claim_a} Training details were not provided."

        initial_validator = self._claims_response(
            "partial",
            [{
                "claim": claim_a,
                "evidence_id": "E1",
                "evidence_quote": claim_a,
            }],
            missing_aspects=["How are embeddings trained?"],
        )
        fallback = self._claims_response(
            "partial",
            [
                {
                    "claim": claim_a,
                    "evidence_id": "E1",
                    "evidence_quote": claim_a,
                },
                {
                    "claim": unsupported_b,
                    "evidence_id": "E2",
                    "evidence_quote": self.chunk_b["text"],
                },
            ],
            missing_aspects=["How are embeddings trained?"],
        )

        def fake_chat(*, model, messages, format=None):
            prompt = messages[0]["content"]
            if "Answer the user's question using ONLY the document context below." in prompt:
                return self._response(generated)
            if "You are a strict evidence-based validator for DocuMind AI." in prompt:
                return initial_validator
            if "You are a document evidence extraction assistant." in prompt:
                return fallback
            if "You are an independent claim-to-evidence verifier." in prompt:
                return self._verifier_response([
                    {"claim_id": "C1", "evidence_id": "E1", "supported": True},
                    {"claim_id": "C2", "evidence_id": "E2", "supported": False},
                ])
            raise AssertionError(f"Unexpected prompt: {prompt}")

        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk_a, self.chunk_b]
        ), patch.object(pipeline.ollama, "chat", side_effect=fake_chat):
            result = pipeline.answer_question(
                question,
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertTrue(details["fallback_extractor_called"])
        self.assertEqual(result["status"], "ok")
        self.assertIn(claim_a, result["answer"])
        self.assertNotIn("trained only on images", result["answer"])
        self.assertIn("Some parts of your question could not be answered", result["answer"])
        self.assertEqual(
            details["verifier_diagnostics"]["final_candidate_decisions"],
            {"C1": "approved", "C2": "rejected"},
        )
        self.assertEqual(
            [(src["id"], src["supports_claims"]) for src in result["sources"]],
            [("chunk-a", [claim_a])],
        )

    def test_duplicate_recovered_claims_are_deduplicated_while_preserving_second_claim(self):
        question = "What does RAG stand for, and what are embeddings in machine learning?"
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        claim_b = "In machine learning, embeddings are numerical vector representations of text."
        generated = f"{claim_a} Other parts are missing."

        initial_validator = self._claims_response(
            "partial",
            [{"claim": claim_a, "evidence_id": "E1", "evidence_quote": claim_a}],
            missing_aspects=["embeddings"],
        )
        # Fallback repeats Claim A without trailing period and with a substring quote, plus Claim B.
        fallback = self._claims_response(
            "supported",
            [
                {
                    "claim": "RAG stands for Retrieval-Augmented Generation",
                    "evidence_id": "E1",
                    "evidence_quote": "Retrieval-Augmented Generation.",
                },
                {
                    "claim": claim_b,
                    "evidence_id": "E2",
                    "evidence_quote": claim_b,
                },
            ],
        )

        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk_a, self.chunk_b]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(generated),
                initial_validator,
                fallback,
                self._verifier_response([
                    {"claim_id": "C1", "evidence_id": "E1", "supported": True},
                    {"claim_id": "C2", "evidence_id": "E2", "supported": True},
                ]),
            ],
        ):
            result = pipeline.answer_question(
                question,
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"].count(claim_a), 1)
        self.assertIn(claim_b, result["answer"])
        self.assertEqual(
            [item["rejection_reason"] for item in details["candidate_associations"]],
            [None, "duplicate_candidate", None],
        )
        self.assertEqual(
            [item["final_inclusion_status"] for item in details["candidate_associations"]],
            ["included", "rejected", "included"],
        )

    def test_incorrect_fallback_evidence_id_is_rejected_without_losing_first_claim(self):
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        claim_b = "In machine learning, embeddings are numerical vector representations of text."
        initial_validator = self._claims_response(
            "partial",
            [{"claim": claim_a, "evidence_id": "E1", "evidence_quote": claim_a}],
            missing_aspects=["embeddings"],
        )
        fallback = self._claims_response(
            "partial",
            [{"claim": claim_b, "evidence_id": "E1", "evidence_quote": claim_b}],
        )

        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk_a, self.chunk_b]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(claim_a),
                initial_validator,
                fallback,
                self._verifier_response([
                    {"claim_id": "C1", "evidence_id": "E1", "supported": True},
                ]),
            ],
        ):
            result = pipeline.answer_question(
                "What is RAG and embeddings?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "ok")
        self.assertIn(claim_a, result["answer"])
        self.assertNotIn("numerical vector", result["answer"])
        self.assertIn("Some parts of your question could not be answered", result["answer"])
        self.assertEqual(details["quote_chunk_rejections"], {"evidence_id_mismatch": 1})
        self.assertEqual(details["candidate_associations"][1]["final_reason"], "evidence_id_mismatch")

    def test_invalid_and_ambiguous_fallback_quotes_are_rejected_safely(self):
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        duplicate_chunk = {
            **self.chunk_b,
            "id": "chunk-b-copy",
            "source": "ml_copy.txt",
            "source_path": "ml_copy.txt",
            "chunk_index": 1,
        }
        initial_validator = self._claims_response(
            "partial",
            [{"claim": claim_a, "evidence_id": "E1", "evidence_quote": claim_a}],
            missing_aspects=["embeddings"],
        )
        fallback = self._claims_response(
            "partial",
            [
                {
                    "claim": "Embeddings use semantic vectors.",
                    "evidence_id": "E2",
                    "evidence_quote": "Fabricated quote not in chunk.",
                },
                {
                    "claim": "In machine learning, embeddings are numerical vector representations of text.",
                    "evidence_id": "E2",
                    "evidence_quote": self.chunk_b["text"],
                },
            ],
        )

        details = {}
        with patch.object(
            pipeline,
            "retrieve_chunks",
            return_value=[self.chunk_a, self.chunk_b, duplicate_chunk],
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(claim_a),
                initial_validator,
                fallback,
                self._verifier_response([
                    {"claim_id": "C1", "evidence_id": "E1", "supported": True},
                ]),
            ],
        ):
            result = pipeline.answer_question(
                "What is RAG and embeddings?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "ok")
        self.assertIn(claim_a, result["answer"])
        self.assertNotIn("semantic vectors", result["answer"])
        self.assertNotIn("numerical vector", result["answer"])
        self.assertEqual(
            details["quote_chunk_rejections"],
            {"quote_not_found": 1, "ambiguous_quote": 1},
        )

    def test_malformed_fallback_output_preserves_already_verified_claim(self):
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        initial_validator = self._claims_response(
            "partial",
            [{"claim": claim_a, "evidence_id": "E1", "evidence_quote": claim_a}],
            missing_aspects=["embeddings"],
        )

        for bad_fallback in (
            self._response("not valid json"),
            self._claims_response(
                "insufficient_context",
                [{"claim": "Bad", "evidence_id": "E1", "evidence_quote": claim_a}],
            ),
        ):
            with self.subTest(bad_fallback=bad_fallback):
                details = {}
                with patch.object(
                    pipeline, "retrieve_chunks", return_value=[self.chunk_a, self.chunk_b]
                ), patch.object(
                    pipeline.ollama,
                    "chat",
                    side_effect=[
                        self._response(claim_a),
                        initial_validator,
                        bad_fallback,
                        self._verifier_response([
                            {"claim_id": "C1", "evidence_id": "E1", "supported": True},
                        ]),
                    ],
                ):
                    result = pipeline.answer_question(
                        "What is RAG and embeddings?",
                        self.collection,
                        diagnostics_callback=details.update,
                    )

                self.assertEqual(result["status"], "ok")
                self.assertIn(claim_a, result["answer"])
                self.assertIn("Some parts of your question could not be answered", result["answer"])
                self.assertIsNotNone(details["fallback_diagnostics"]["error"])

    def test_fallback_exception_preserves_already_verified_supported_claim(self):
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        initial_validator = self._claims_response(
            "partial",
            [{"claim": claim_a, "evidence_id": "E1", "evidence_quote": claim_a}],
            missing_aspects=["embeddings"],
        )

        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk_a, self.chunk_b]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(claim_a),
                initial_validator,
                RuntimeError("temporary fallback failure"),
                self._verifier_response([
                    {"claim_id": "C1", "evidence_id": "E1", "supported": True},
                ]),
            ],
        ):
            result = pipeline.answer_question(
                "What is RAG and embeddings?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "ok")
        self.assertIn(claim_a, result["answer"])
        self.assertIn("Some parts of your question could not be answered", result["answer"])
        self.assertEqual(details["fallback_error"], "RuntimeError")
        self.assertIn("RuntimeError", details["fallback_diagnostics"]["error"])

    def test_stage_diagnostics_trace_prompts_responses_and_stay_out_of_routine_logs(self):
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        claim_b = "In machine learning, embeddings are numerical vector representations of text."
        generated = f"{claim_a} Bad unquoted claim."
        initial_validator = self._claims_response(
            "partial",
            [
                {"claim": claim_a, "evidence_id": "E1", "evidence_quote": claim_a},
                {"claim": "Bad unquoted claim.", "evidence_id": "E1", "evidence_quote": "Missing quote"},
            ],
            missing_aspects=["embeddings"],
            reason="Second claim lacks a valid quote.",
        )
        recheck = self._claims_response(
            "partial",
            [{"claim": claim_a, "evidence_id": "E1", "evidence_quote": claim_a}],
            missing_aspects=["embeddings"],
            reason="Recovered only claim A from answer.",
        )
        fallback = self._claims_response(
            "supported",
            [{"claim": claim_b, "evidence_id": "E2", "evidence_quote": claim_b}],
            missing_aspects=[],
            reason="Recovered claim B from E2.",
        )

        output = io.StringIO()
        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk_a, self.chunk_b]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(generated),
                initial_validator,
                recheck,
                fallback,
                self._verifier_response([
                    {"claim_id": "C1", "evidence_id": "E1", "supported": True},
                    {"claim_id": "C2", "evidence_id": "E2", "supported": True},
                ]),
            ],
        ), redirect_stdout(output):
            result = pipeline.answer_question(
                "What is RAG and what are embeddings?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "ok")
        routine_line = next(
            line for line in output.getvalue().splitlines()
            if line.startswith("RAG_VALIDATION_DIAGNOSTICS ")
        )
        routine = json.loads(routine_line.split(" ", 1)[1])
        for private_key in (
            "candidate_associations",
            "verifier_diagnostics",
            "validator_diagnostics",
            "recheck_diagnostics",
            "fallback_diagnostics",
        ):
            self.assertNotIn(private_key, routine)
        self.assertNotIn("Retrieval-Augmented Generation", routine_line)
        self.assertNotIn("Labeled retrieved evidence", routine_line)

        v_trace = details["validator_diagnostics"]
        self.assertIn("You are a strict evidence-based validator", v_trace["prompt"])
        self.assertEqual(v_trace["raw_response_content"], initial_validator["message"]["content"])
        self.assertEqual(v_trace["parsed_decision"], "partial")
        self.assertEqual(v_trace["reason"], "Second claim lacks a valid quote.")
        self.assertEqual(v_trace["missing_aspects"], ["embeddings"])
        self.assertIs(v_trace["quote_validity"], False)

        r_trace = details["recheck_diagnostics"]
        self.assertTrue(r_trace["called"])
        self.assertIn("You are an evidence extraction assistant.", r_trace["prompt"])
        self.assertEqual(r_trace["raw_response_content"], recheck["message"]["content"])
        self.assertEqual(r_trace["parsed_decision"], "partial")
        self.assertEqual(r_trace["reason"], "Recovered only claim A from answer.")
        self.assertEqual(r_trace["candidate_count"], 1)

        f_trace = details["fallback_diagnostics"]
        self.assertTrue(f_trace["called"])
        self.assertIn("You are a document evidence extraction assistant.", f_trace["prompt"])
        self.assertEqual(f_trace["raw_response_content"], fallback["message"]["content"])
        self.assertEqual(f_trace["parsed_decision"], "supported")
        self.assertEqual(f_trace["reason"], "Recovered claim B from E2.")
        self.assertEqual(f_trace["candidate_count"], 1)

        ver_trace = details["verifier_diagnostics"]
        self.assertIn("You are an independent claim-to-evidence verifier.", ver_trace["prompt"])
        self.assertEqual(ver_trace["final_candidate_decisions"], {"C1": "approved", "C2": "approved"})

    def test_diagnostics_handle_missing_fields_and_malformed_validator_response_safely(self):
        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk_a]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response("RAG stands for Retrieval-Augmented Generation."),
                self._response("not json"),
            ],
        ):
            result = pipeline.answer_question(
                "What is RAG?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "invalid_model_response")
        v_trace = details["validator_diagnostics"]
        self.assertFalse(v_trace["json_parse_success"])
        self.assertEqual(v_trace["raw_response_content"], "not json")
        self.assertIsNone(v_trace["parsed_decision"])
        self.assertIsNone(v_trace["reason"])
        self.assertIsNone(v_trace["missing_aspects"])
        self.assertFalse(details["recheck_diagnostics"]["called"])
        self.assertFalse(details["fallback_diagnostics"]["called"])

    def test_quote_extraction_prompts_enforce_strict_contiguous_quotes(self):
        claim_a = "RAG stands for Retrieval-Augmented Generation."
        bad_initial = self._claims_response(
            "partial",
            [{"claim": claim_a, "evidence_id": "E1", "evidence_quote": "not found"}],
        )
        recheck = self._claims_response("insufficient_context", [])
        fallback = self._claims_response("insufficient_context", [])

        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk_a]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(claim_a), bad_initial, recheck, fallback],
        ):
            pipeline.answer_question(
                "What is RAG?",
                self.collection,
                diagnostics_callback=details.update,
            )

        for prompt in (
            details["validator_diagnostics"]["prompt"],
            details["recheck_diagnostics"]["prompt"],
        ):
            lowered = " ".join(prompt.casefold().split())
            self.assertIn("shortest relevant, exact, contiguous quotation", lowered)
            self.assertIn("one quote per claim", lowered)
            self.assertIn("combine separate passages into a fabricated quotation", lowered)
            self.assertIn("paraphrase inside quotation marks", lowered)
            self.assertIn("evidence_id", lowered)
            self.assertIn("missing_aspects", lowered)

    def test_fallback_prompt_uses_neutral_schema_without_first_chunk_example_bias(self):
        unrelated_first = {
            **self.chunk_a,
            "id": "chunk-python",
            "source": "python_notes.txt",
            "source_path": "python_notes.txt",
            "text": "Python is a high-level programming language.",
        }
        relevant_second = {
            **self.chunk_b,
            "id": "chunk-rag",
            "source": "rag_notes.txt",
            "source_path": "rag_notes.txt",
            "text": "RAG stands for Retrieval-Augmented Generation.",
        }
        refusal = "The provided documents do not contain enough information to answer this question."
        fallback = self._claims_response(
            "partial",
            [{
                "claim": "RAG stands for Retrieval-Augmented Generation.",
                "evidence_id": "E2",
                "evidence_quote": "RAG stands for Retrieval-Augmented Generation.",
            }],
            missing_aspects=["Who created Python?"],
        )

        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[unrelated_first, relevant_second]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(refusal),
                self._claims_response("insufficient_context", []),
                self._claims_response("insufficient_context", []),
                fallback,
                self._verifier_response([
                    {"claim_id": "C1", "evidence_id": "E2", "supported": True},
                ]),
            ],
        ):
            result = pipeline.answer_question(
                "What does RAG stand for, and who created Python?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "ok")
        self.assertIn("RAG stands for Retrieval-Augmented Generation.", result["answer"])
        fallback_prompt = details["fallback_diagnostics"]["prompt"]
        self.assertIn("all labeled retrieved evidence (not just the first chunk)", fallback_prompt.casefold())
        self.assertNotIn('"evidence_quote": "Python is a high-level programming language."', fallback_prompt)
        self.assertTrue(pipeline._is_placeholder_claim("<concise answer to a supported part of the question>"))

    def test_lazy_default_collection_honors_documind_chroma_path_override(self):
        lazy = pipeline._LazyDefaultCollection()
        sentinel = object()
        with patch.dict("os.environ", {"DOCUMIND_CHROMA_PATH": "C:/temp/isolated_demo_db"}), patch.object(
            pipeline, "create_collection", return_value=sentinel
        ) as create_col:
            self.assertIs(lazy._get(), sentinel)
            create_col.assert_called_once_with(path="C:/temp/isolated_demo_db")

        lazy_default = pipeline._LazyDefaultCollection()
        with patch.dict("os.environ", {}, clear=True), patch.object(
            pipeline, "create_collection", return_value=sentinel
        ) as create_col:
            self.assertIs(lazy_default._get(), sentinel)
            create_col.assert_called_once_with(path=pipeline.os.path.join(".", "chroma_db"))


if __name__ == "__main__":
    unittest.main()
