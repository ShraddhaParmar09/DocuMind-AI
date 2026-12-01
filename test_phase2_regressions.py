"""Isolated regression coverage for Phase 2 reliability fixes.

These tests replace ChromaDB during import so the repository's persistent
./chroma_db is never opened or changed.
"""

import ast
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch


def _install_safe_dependency_stubs():
    chromadb = types.ModuleType("chromadb")

    class EmptyCollection:
        def count(self):
            return 0

    class Client:
        def get_or_create_collection(self, **_kwargs):
            return EmptyCollection()

    chromadb.PersistentClient = lambda **_kwargs: Client()
    utils = types.ModuleType("chromadb.utils")
    embedding_functions = types.ModuleType("chromadb.utils.embedding_functions")
    embedding_functions.SentenceTransformerEmbeddingFunction = lambda **_kwargs: object()
    utils.embedding_functions = embedding_functions
    chromadb.utils = utils

    ollama = types.ModuleType("ollama")
    ollama.chat = lambda **_kwargs: None
    sys.modules["chromadb"] = chromadb
    sys.modules["chromadb.utils"] = utils
    sys.modules["chromadb.utils.embedding_functions"] = embedding_functions
    sys.modules["ollama"] = ollama


_install_safe_dependency_stubs()
pipeline = importlib.import_module("rag_pipeline")
answer_evaluation = importlib.import_module("evaluate_answers")


class FakeCollection:
    def count(self):
        return 1


class Phase2RegressionTests(unittest.TestCase):
    def setUp(self):
        self.collection = FakeCollection()
        self.chunk = {
            "id": "chunk-1",
            "source": "notes.txt",
            "source_path": "notes.txt",
            "chunk_index": 0,
            "page_number": None,
            "text": "RAG stands for Retrieval-Augmented Generation.",
            "similarity": 0.9,
        }

    @staticmethod
    def _response(content):
        return {"message": {"content": content}}

    @classmethod
    def _verifier_response(cls, claim_id="C1", evidence_id="E1", supported=True):
        return cls._response(
            '{"checks":[{"claim_id":"'
            + claim_id
            + '","evidence_id":"'
            + evidence_id
            + '","supported":'
            + ("true" if supported else "false")
            + "}]}"
        )

    @classmethod
    def _claims_response(cls, decision, claims, missing_aspects=None):
        return cls._response(json.dumps({
            "decision": decision,
            "claims": claims,
            "missing_aspects": missing_aspects or [],
        }))

    @staticmethod
    def _diagnostics(output):
        line = next(
            item for item in output.getvalue().splitlines()
            if item.startswith("RAG_VALIDATION_DIAGNOSTICS ")
        )
        return json.loads(line.split(" ", 1)[1])

    def test_empty_txt_and_empty_pdf_extraction_are_not_indexable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "empty.txt")
            with open(path, "w", encoding="utf-8"):
                pass
            with patch.object(pipeline, "index_document") as index:
                self.assertFalse(pipeline.prepare_document(path))
                index.assert_not_called()

        # Exercise the real app extraction function without importing and
        # executing Streamlit's top-level UI or opening a database.
        app_tree = ast.parse(Path("app.py").read_text(encoding="utf-8"))
        function_node = next(
            node for node in app_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "extract_text"
        )

        class EmptyPage:
            def extract_text(self):
                return ""

        class EmptyPdfReader:
            def __init__(self, _stream):
                self.pages = [EmptyPage()]

        namespace = {"io": io, "PdfReader": EmptyPdfReader}
        exec(compile(ast.Module(body=[function_node], type_ignores=[]), "app.py", "exec"), namespace)

        class Upload:
            name = "empty.pdf"

            def getvalue(self):
                return b"mock empty PDF"

        extracted_pdf = namespace["extract_text"](Upload())
        self.assertEqual(extracted_pdf, "")

        # Both decoded empty TXT and PDF extraction results are rejected
        # by the same pre-indexing guard in the app.
        self.assertFalse(pipeline.has_readable_content(""))
        self.assertFalse(pipeline.has_readable_content("  \n"))
        self.assertFalse(pipeline.has_readable_content(extracted_pdf))
        self.assertTrue(pipeline.has_readable_content("page text"))

    def test_oversized_unbroken_paragraph_keeps_all_characters(self):
        source = "x" * 2350
        chunks = pipeline.create_chunks([source], chunk_size=400, overlap=40)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 400 for chunk in chunks))
        # Every input position must occur in at least one returned chunk.
        covered = [False] * len(source)
        cursor = 0
        for chunk in chunks:
            start = source.find(chunk, cursor)
            if start < 0:
                start = source.find(chunk)
            self.assertGreaterEqual(start, 0)
            for index in range(start, start + len(chunk)):
                covered[index] = True
            cursor = max(cursor, start + len(chunk) - 40)
        self.assertTrue(all(covered))

    def test_same_filename_uses_distinct_stable_identity(self):
        path = os.path.join("data", "notes.txt")
        first = pipeline.choose_upload_source_id(path, "first content", [])
        second = pipeline.choose_upload_source_id(
            path,
            "different content",
            [{"source_path": first}],
        )
        self.assertEqual(first, os.path.normcase(os.path.abspath(path)))
        self.assertNotEqual(first, second)
        self.assertEqual(
            second,
            pipeline.choose_upload_source_id(
                path,
                "different content",
                [{"source_path": first}],
            ),
        )

    def test_ollama_connection_failure_is_distinguishable(self):
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama, "chat", side_effect=ConnectionError("connection refused")
        ):
            result = pipeline.answer_question("What is RAG?", self.collection)
        self.assertEqual(result["status"], "ollama_unavailable")
        self.assertIn("connect to Ollama", result["answer"])

    def test_invalid_generation_response_is_distinguishable(self):
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama, "chat", return_value={"message": {"content": None}}
        ):
            result = pipeline.answer_question("What is RAG?", self.collection)
        self.assertEqual(result["status"], "invalid_model_response")
        self.assertEqual(result["sources"], [])

    def test_validator_connection_failure_is_distinguishable(self):
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response("RAG stands for Retrieval-Augmented Generation."),
                         ConnectionError("connection refused")],
        ):
            result = pipeline.answer_question("What is RAG?", self.collection)
        self.assertEqual(result["status"], "ollama_unavailable")
        self.assertIn("while validating", result["answer"])

    def test_invalid_validator_json_is_distinguishable(self):
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response("RAG stands for Retrieval-Augmented Generation."),
                         self._response("not json")],
        ):
            result = pipeline.answer_question("What is RAG?", self.collection)
        self.assertEqual(result["status"], "invalid_model_response")
        self.assertEqual(result["sources"], [])

    def test_partial_answer_returns_only_supported_claims(self):
        generated = (
            "RAG stands for Retrieval-Augmented Generation. "
            "Python was created by Ada Lovelace."
        )
        validator = self._response(
            '{"decision":"unsupported","reason":"One claim is unsupported",'
            '"claims":[],"missing_aspects":[]}'
        )
        recheck = self._response(
            '{"decision":"partial","reason":"One part is supported",'
            '"claims":[{"claim":"RAG stands for Retrieval-Augmented Generation.",'
            '"evidence_id":"E1",'
            '"evidence_quote":"RAG stands for Retrieval-Augmented Generation."}],'
            '"missing_aspects":["Who created Python"]}'
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(generated),
                validator,
                recheck,
                self._claims_response("insufficient_context", []),
                self._verifier_response(),
            ],
        ):
            result = pipeline.answer_question("What is RAG and who created Python?", self.collection)

        self.assertEqual(result["status"], "ok")
        self.assertIn("RAG stands for Retrieval-Augmented Generation.", result["answer"])
        self.assertNotIn("Ada Lovelace", result["answer"])
        self.assertIn("Some parts of your question could not be answered", result["answer"])
        self.assertNotIn("Who created Python", result["answer"])
        self.assertEqual(
            result["sources"][0]["supports_claims"],
            ["RAG stands for Retrieval-Augmented Generation."],
        )

    def test_supported_claim_survives_recheck_insufficient_context(self):
        generated = (
            "RAG stands for Retrieval-Augmented Generation. "
            "Python was created by Ada Lovelace."
        )
        initial = self._claims_response(
            "partial",
            [
                {
                    "claim": "RAG stands for Retrieval-Augmented Generation.",
                    "evidence_id": "E1",
                    "evidence_quote": "RAG stands for Retrieval-Augmented Generation.",
                },
                {
                    "claim": "Python was created by Ada Lovelace.",
                    "evidence_id": "E1",
                    "evidence_quote": "Quote that is not in the evidence.",
                },
            ],
        )
        recheck_insufficient = self._claims_response("insufficient_context", [])
        output = io.StringIO()
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(generated),
                initial,
                recheck_insufficient,
                self._claims_response("insufficient_context", []),
                self._verifier_response(),
            ],
        ), redirect_stdout(output):
            result = pipeline.answer_question("What is RAG and who created Python?", self.collection)

        self.assertEqual(result["status"], "ok")
        self.assertIn("RAG stands for Retrieval-Augmented Generation.", result["answer"])
        self.assertNotIn("Ada Lovelace", result["answer"])
        self.assertIn("Some parts of your question could not be answered", result["answer"])
        diagnostic = self._diagnostics(output)
        self.assertEqual(diagnostic["initial_validator_decision"], "partial")
        self.assertEqual(diagnostic["recheck_decision"], "insufficient_context")
        self.assertEqual(diagnostic["approved_claim_count"], 1)
        self.assertEqual(diagnostic["final_response_status"], "ok")

    def test_generator_refusal_recovers_only_evidence_verified_claim(self):
        refusal = "The provided documents do not contain enough information to answer this question."
        fallback_claim = "RAG stands for Retrieval-Augmented Generation."
        fallback = self._claims_response(
            "partial",
            [{
                "claim": fallback_claim,
                "evidence_id": "E1",
                "evidence_quote": fallback_claim,
            }],
            ["Python creator"],
        )
        verifier_raw = '{"checks":[{"claim_id":"C1","evidence_id":"E1","supported":true}]}'
        output = io.StringIO()
        details = {}
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(refusal),
                self._claims_response("insufficient_context", []),
                self._claims_response("insufficient_context", []),
                fallback,
                self._response(verifier_raw),
            ],
        ) as chat, redirect_stdout(output):
            result = pipeline.answer_question(
                "What is RAG and who created Python?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "ok")
        self.assertIn(fallback_claim, result["answer"])
        self.assertNotIn(refusal, result["answer"])
        routine_diagnostics = self._diagnostics(output)
        self.assertTrue(routine_diagnostics["fallback_extractor_called"])
        self.assertEqual(routine_diagnostics["fallback_candidate_count"], 1)
        self.assertEqual(routine_diagnostics["verifier_calls"], 1)
        candidate = details["candidate_associations"][0]
        self.assertEqual(candidate["candidate_id"], "E1")
        self.assertEqual(candidate["candidate_origin"], "evidence_extractor")
        self.assertEqual(candidate["claim_text"], fallback_claim)
        self.assertEqual(candidate["candidate_evidence_id"], "E1")
        self.assertEqual(candidate["candidate_quote_text"], fallback_claim)
        self.assertEqual(candidate["quote_match_outcome"], "exact_unique_match")
        self.assertEqual(candidate["matched_source_name"], "notes.txt")
        self.assertEqual(candidate["matched_chunk_index"], 0)
        self.assertIs(candidate["evidence_id_consistency"], True)
        self.assertEqual(candidate["final_verifier_decision"], "approved")
        fallback_prompt = chat.call_args_list[3].kwargs["messages"][0]["content"]
        self.assertIn(fallback_claim, fallback_prompt)
        self.assertNotIn("Supported factual claim.", fallback_prompt)
        self.assertNotIn("candidate_associations", routine_diagnostics)
        self.assertNotIn("verifier_diagnostics", routine_diagnostics)
        verifier_trace = details["verifier_diagnostics"]
        self.assertEqual(verifier_trace["raw_response_content"], verifier_raw)
        self.assertEqual(verifier_trace["candidate_ids_expected"], ["C1"])
        self.assertEqual(verifier_trace["candidate_ids_received"], ["C1"])
        self.assertTrue(verifier_trace["json_parse_success"])
        self.assertEqual(
            verifier_trace["json_parse_result"],
            {"checks": [{"claim_id": "C1", "evidence_id": "E1", "supported": True}]},
        )
        self.assertTrue(verifier_trace["schema_validation_success"])
        self.assertEqual(verifier_trace["final_candidate_decisions"], {"C1": "approved"})
        verifier_request = verifier_trace["request_payload"]
        self.assertEqual(verifier_request["model"], "qwen2.5:3b")
        self.assertEqual(verifier_request["format"], "json")
        self.assertIn(fallback_claim, verifier_request["messages"][0]["content"])

    def test_vague_fallback_placeholder_is_rejected_before_verification(self):
        refusal = "The provided documents do not contain enough information to answer this question."
        generic_claim = "Supported factual claim."
        fallback = self._claims_response(
            "partial",
            [{
                "claim": generic_claim,
                "evidence_id": "E1",
                "evidence_quote": "RAG stands for Retrieval-Augmented Generation.",
            }],
        )
        details = {}
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(refusal),
                self._claims_response("insufficient_context", []),
                self._claims_response("insufficient_context", []),
                fallback,
            ],
        ) as chat:
            result = pipeline.answer_question(
                "What is RAG and who created Python?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertNotIn(generic_claim, result["answer"])
        self.assertEqual(chat.call_count, 4)
        candidate = details["candidate_associations"][0]
        self.assertEqual(candidate["candidate_origin"], "evidence_extractor")
        self.assertEqual(candidate["quote_match_outcome"], "exact_unique_match")
        self.assertEqual(candidate["rejection_reason"], "vague_placeholder_claim")
        self.assertFalse(candidate["independent_verifier_called"])
        self.assertIsNone(candidate["final_verifier_decision"])

    def test_unsupported_fallback_claim_is_rejected_by_verifier(self):
        unsupported_claim = "Python was created by Ada Lovelace."
        fallback = self._claims_response(
            "partial",
            [{
                "claim": unsupported_claim,
                "evidence_id": "E1",
                "evidence_quote": "RAG stands for Retrieval-Augmented Generation.",
            }],
            ["RAG expansion"],
        )
        details = {}
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response("The provided documents do not contain enough information to answer this question."),
                self._claims_response("insufficient_context", []),
                self._claims_response("insufficient_context", []),
                fallback,
                self._verifier_response(supported=False),
            ],
        ):
            result = pipeline.answer_question(
                "What is RAG and who created Python?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "unsupported_claims")
        self.assertNotIn("Ada Lovelace", result["answer"])
        self.assertEqual(
            details["candidate_associations"][0]["final_verifier_decision"],
            "rejected",
        )
        self.assertEqual(
            details["verifier_diagnostics"]["final_candidate_decisions"],
            {"C1": "rejected"},
        )

    def test_invalid_fallback_quote_is_rejected_before_verification(self):
        fallback = self._claims_response(
            "partial",
            [{
                "claim": "RAG stands for Retrieval-Augmented Generation.",
                "evidence_id": "E1",
                "evidence_quote": "A fabricated quote.",
            }],
        )
        output = io.StringIO()
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response("The provided documents do not contain enough information to answer this question."),
                self._claims_response("insufficient_context", []),
                self._claims_response("insufficient_context", []),
                fallback,
            ],
        ), redirect_stdout(output):
            result = pipeline.answer_question("What is RAG?", self.collection)

        self.assertEqual(result["status"], "insufficient_evidence")
        diagnostic = self._diagnostics(output)
        self.assertEqual(diagnostic["quote_chunk_rejections"], {"quote_not_found": 1})
        self.assertEqual(diagnostic["verifier_calls"], 0)

    def test_quote_matching_keeps_existing_whitespace_and_case_normalization(self):
        chunk = {
            **self.chunk,
            "text": "RAG\tstands for Retrieval-Augmented\nGeneration.",
            "evidence_id": "E1",
        }
        matched, reason = pipeline._resolve_claim_evidence(
            "E1", "rag stands for retrieval-augmented generation.", [chunk]
        )
        self.assertIs(matched, chunk)
        self.assertIsNone(reason)

    def test_quote_punctuation_and_unicode_normalization_differences_fail(self):
        chunk = {**self.chunk, "text": "A caf\u00e9 is a place.", "evidence_id": "E1"}
        for quote in ("A cafe is a place.", "A cafe\u0301 is a place.", "A caf\u00e9, is a place."):
            with self.subTest(quote=quote):
                matched, reason = pipeline._resolve_claim_evidence("E1", quote, [chunk])
                self.assertIsNone(matched)
                self.assertEqual(reason, "quote_not_found")

    def test_quote_mapping_reports_missing_and_wrong_evidence_id(self):
        chunk = {**self.chunk, "evidence_id": "E1"}
        self.assertEqual(
            pipeline._resolve_claim_evidence("E1", "not present", [chunk]),
            (None, "quote_not_found"),
        )
        self.assertEqual(
            pipeline._resolve_claim_evidence(
                "E2", "RAG stands for Retrieval-Augmented Generation.", [chunk]
            ),
            (None, "evidence_id_mismatch"),
        )

    def test_wrong_fallback_evidence_id_is_rejected_before_verification(self):
        fallback = self._claims_response(
            "partial",
            [{
                "claim": "RAG stands for Retrieval-Augmented Generation.",
                "evidence_id": "E9",
                "evidence_quote": "RAG stands for Retrieval-Augmented Generation.",
            }],
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response("The provided documents do not contain enough information to answer this question."),
                self._claims_response("insufficient_context", []),
                self._claims_response("insufficient_context", []),
                fallback,
            ],
        ):
            result = pipeline.answer_question("What is RAG?", self.collection)

        self.assertEqual(result["status"], "insufficient_evidence")

    def test_embeddings_claim_with_valid_evidence_succeeds(self):
        embedding_chunk = {
            **self.chunk,
            "text": "Embeddings represent text as numerical vectors.",
        }
        claim = "Embeddings represent text as numerical vectors."
        supported = self._claims_response(
            "supported",
            [{"claim": claim, "evidence_id": "E1", "evidence_quote": claim}],
        )
        output = io.StringIO()
        with patch.object(pipeline, "retrieve_chunks", return_value=[embedding_chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(claim), supported, self._verifier_response()],
        ), redirect_stdout(output):
            result = pipeline.answer_question("What are embeddings?", self.collection)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], claim)
        diagnostic = self._diagnostics(output)
        self.assertEqual(diagnostic["initial_validator_decision"], "supported")
        self.assertEqual(diagnostic["candidate_claim_count"], 1)
        self.assertEqual(diagnostic["quote_chunk_rejections"], {})
        self.assertEqual(diagnostic["verifier_calls"], 1)
        self.assertEqual(diagnostic["verifier_decisions"], [{"claim_id": "C1", "decision": "approved"}])
        self.assertNotIn("candidate_associations", diagnostic)
        self.assertNotIn("verifier_diagnostics", diagnostic)

    def test_embeddings_claim_with_invalid_quote_fails_closed(self):
        embedding_chunk = {
            **self.chunk,
            "text": "Embeddings represent text as numerical vectors.",
        }
        claim = "Embeddings represent text as numerical vectors."
        supported = self._claims_response(
            "supported",
            [{"claim": claim, "evidence_id": "E1", "evidence_quote": "Embeddings use magic."}],
        )
        output = io.StringIO()
        details = {}
        with patch.object(pipeline, "retrieve_chunks", return_value=[embedding_chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(claim), supported],
        ), redirect_stdout(output):
            result = pipeline.answer_question(
                "What are embeddings?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "unsupported_claims")
        diagnostic = self._diagnostics(output)
        self.assertEqual(diagnostic["quote_chunk_rejections"], {"quote_not_found": 1})
        self.assertEqual(diagnostic["verifier_calls"], 0)
        candidate = details["candidate_associations"][0]
        self.assertEqual(candidate["candidate_origin"], "generated_answer")
        self.assertEqual(candidate["claim_text"], claim)
        self.assertEqual(candidate["candidate_quote_text"], "Embeddings use magic.")
        self.assertEqual(candidate["quote_match_outcome"], "quote_not_found")
        self.assertIsNone(candidate["matched_source_name"])
        self.assertIsNone(candidate["matched_chunk_index"])
        self.assertIsNone(candidate["evidence_id_consistency"])
        self.assertFalse(candidate["independent_verifier_called"])
        self.assertIsNone(candidate["final_verifier_decision"])

    def test_wrong_evidence_id_trace_identifies_actual_unique_quote_chunk(self):
        unrelated = {
            **self.chunk,
            "id": "chunk-2",
            "source": "other.txt",
            "source_path": "other.txt",
            "chunk_index": 4,
            "text": "The moon is made of cheese.",
        }
        claim = "RAG stands for Retrieval-Augmented Generation."
        supported = self._claims_response(
            "supported",
            [{
                "claim": claim,
                "evidence_id": "E1",
                "evidence_quote": "The moon is made of cheese.",
            }],
        )
        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[self.chunk, unrelated]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(claim), supported],
        ) as chat:
            result = pipeline.answer_question(
                "What is RAG?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "unsupported_claims")
        self.assertEqual(chat.call_count, 2)
        candidate = details["candidate_associations"][0]
        self.assertEqual(candidate["quote_match_outcome"], "exact_match_wrong_id")
        self.assertEqual(candidate["matched_source_name"], "other.txt")
        self.assertEqual(candidate["matched_chunk_index"], 4)
        self.assertIs(candidate["evidence_id_consistency"], False)
        self.assertFalse(candidate["independent_verifier_called"])

    def test_malformed_verifier_checks_are_recorded_and_fail_closed(self):
        embedding_chunk = {
            **self.chunk,
            "text": "Embeddings represent text as numerical vectors.",
        }
        claim = "Embeddings represent text as numerical vectors."
        supported = self._claims_response(
            "supported",
            [{"claim": claim, "evidence_id": "E1", "evidence_quote": claim}],
        )
        raw_verifier_response = '{"checks":[]}'
        details = {}
        with patch.object(
            pipeline, "retrieve_chunks", return_value=[embedding_chunk]
        ), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(claim),
                supported,
                self._response(raw_verifier_response),
            ],
        ):
            result = pipeline.answer_question(
                "What are embeddings?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "invalid_model_response")
        trace = details["verifier_diagnostics"]
        self.assertEqual(trace["raw_response_content"], raw_verifier_response)
        self.assertTrue(trace["json_parse_success"])
        self.assertEqual(trace["json_parse_result"], {"checks": []})
        self.assertFalse(trace["schema_validation_success"])
        self.assertEqual(
            trace["schema_failure_reason"],
            "check_count_mismatch: expected 1, received 0",
        )
        self.assertEqual(trace["candidate_ids_expected"], ["C1"])
        self.assertEqual(trace["candidate_ids_received"], [])
        self.assertEqual(trace["final_candidate_decisions"], {})
        candidate = details["candidate_associations"][0]
        self.assertTrue(candidate["independent_verifier_called"])
        self.assertIsNone(candidate["final_verifier_decision"])

    def test_invalid_verifier_json_records_parse_failure_and_fails_closed(self):
        claim = "RAG stands for Retrieval-Augmented Generation."
        supported = self._claims_response(
            "supported",
            [{"claim": claim, "evidence_id": "E1", "evidence_quote": claim}],
        )
        raw_verifier_response = "not valid JSON"
        details = {}
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(claim),
                supported,
                self._response(raw_verifier_response),
            ],
        ):
            result = pipeline.answer_question(
                "What is RAG?",
                self.collection,
                diagnostics_callback=details.update,
            )

        self.assertEqual(result["status"], "invalid_model_response")
        trace = details["verifier_diagnostics"]
        self.assertEqual(trace["raw_response_content"], raw_verifier_response)
        self.assertFalse(trace["json_parse_success"])
        self.assertIsNone(trace["json_parse_result"])
        self.assertFalse(trace["schema_validation_success"])
        self.assertTrue(trace["schema_failure_reason"].startswith("json_parse_error: ValueError:"))
        self.assertEqual(trace["candidate_ids_expected"], ["C1"])
        self.assertEqual(trace["candidate_ids_received"], [])
        self.assertEqual(trace["final_candidate_decisions"], {})

    def test_unsupported_claim_is_never_returned(self):
        generated = "RAG stands for Retrieval-Augmented Generation. Ada Lovelace created Python."
        unsupported = self._response(
            '{"decision":"unsupported","reason":"No evidence for creator",'
            '"claims":[],"missing_aspects":[]}'
        )
        recheck = self._response(
            '{"decision":"unsupported","reason":"Could not safely isolate claims",'
            '"claims":[],"missing_aspects":[]}'
        )
        fallback = self._response(
            '{"decision":"insufficient_context","claims":[],"missing_aspects":[]}'
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(generated), unsupported, recheck, fallback],
        ):
            result = pipeline.answer_question("What is RAG?", self.collection)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertNotIn("Ada Lovelace", result["answer"])
        self.assertNotIn("Ada Lovelace", " ".join(item["text"] for item in result["sources"]))

    def test_unrelated_quote_in_another_chunk_is_rejected(self):
        unrelated = {
            **self.chunk,
            "id": "chunk-2",
            "source": "other.txt",
            "source_path": "other.txt",
            "chunk_index": 4,
            "text": "The moon is made of cheese.",
        }
        answer = "RAG stands for Retrieval-Augmented Generation."
        supported = self._response(
            '{"decision":"supported","claims":[{"claim":"'
            + answer
            + '","evidence_id":"E1",'
            + '"evidence_quote":"The moon is made of cheese."}],'
            '"missing_aspects":[]}'
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk, unrelated]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(answer), supported],
        ) as chat:
            result = pipeline.answer_question("What is RAG?", self.collection)

        self.assertEqual(result["status"], "unsupported_claims")
        self.assertIn("do not contain enough information", result["answer"])
        self.assertEqual(chat.call_count, 2)  # Evidence ID mismatch fails before verification.

    def test_quote_repeated_across_chunks_is_ambiguous_and_rejected(self):
        duplicate = {
            **self.chunk,
            "id": "chunk-2",
            "source": "copy.txt",
            "source_path": "copy.txt",
            "chunk_index": 1,
        }
        answer = "RAG stands for Retrieval-Augmented Generation."
        supported = self._response(
            '{"decision":"supported","claims":[{"claim":"'
            + answer
            + '","evidence_id":"E1",'
            + '"evidence_quote":"RAG stands for Retrieval-Augmented Generation."}],'
            '"missing_aspects":[]}'
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk, duplicate]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(answer), supported],
        ) as chat:
            result = pipeline.answer_question("What is RAG?", self.collection)

        self.assertEqual(result["status"], "unsupported_claims")
        self.assertIn("do not contain enough information", result["answer"])
        self.assertEqual(chat.call_count, 2)

    def test_llm_validator_approval_does_not_override_failed_entailment(self):
        answer = "The moon is made of cheese."
        approved = self._response(
            '{"decision":"supported","claims":[{"claim":"'
            + answer
            + '","evidence_id":"E1",'
            + '"evidence_quote":"RAG stands for Retrieval-Augmented Generation."}],'
            '"missing_aspects":[]}'
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(answer),
                approved,
                self._verifier_response(supported=False),
            ],
        ):
            result = pipeline.answer_question("What is the moon made of?", self.collection)

        self.assertEqual(result["status"], "unsupported_claims")
        self.assertIn("do not contain enough information", result["answer"])
        self.assertNotIn("moon is made of cheese", result["answer"].casefold())

    def test_malformed_missing_aspects_use_fixed_safe_message(self):
        answer = "RAG stands for Retrieval-Augmented Generation."
        partial = self._response(
            '{"decision":"partial","claims":[{"claim":"'
            + answer
            + '","evidence_id":"E1",'
            + '"evidence_quote":"RAG stands for Retrieval-Augmented Generation."}],'
            '"missing_aspects":["FABRICATED: Python creator is Ada Lovelace",{"bad":"value"}]}'
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[
                self._response(answer),
                partial,
                self._claims_response("insufficient_context", []),
                self._verifier_response(),
            ],
        ):
            result = pipeline.answer_question("What is RAG and who created Python?", self.collection)

        self.assertEqual(result["status"], "ok")
        self.assertIn("Some parts of your question could not be answered", result["answer"])
        self.assertNotIn("FABRICATED", result["answer"])
        self.assertNotIn("Ada Lovelace", result["answer"])

    def test_fully_unsupported_question_returns_refusal(self):
        answer = "The population of Mars is 900 million."
        unsupported = self._response(
            '{"decision":"unsupported","claims":[],"missing_aspects":[]}'
        )
        insufficient = self._response(
            '{"decision":"insufficient_context","claims":[],"missing_aspects":["population"]}'
        )
        fallback = self._response(
            '{"decision":"insufficient_context","claims":[],"missing_aspects":[]}'
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(answer), unsupported, insufficient, fallback],
        ):
            result = pipeline.answer_question("What is the population of Mars?", self.collection)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("do not contain enough information", result["answer"])
        self.assertNotIn("900 million", result["answer"])

    def test_mixed_question_evaluation_accepts_safe_partial_only(self):
        test_case = next(
            case for case in answer_evaluation.TEST_CASES
            if case["question"] == "What does RAG stand for, and who created Python?"
        )
        safe_partial = (
            "RAG stands for Retrieval-Augmented Generation. "
            "Some parts of your question could not be answered "
            "from the provided documents."
        )
        hallucinated = (
            "RAG stands for Retrieval-Augmented Generation. "
            "Python was created by Ada Lovelace. "
            "Some parts of your question could not be answered "
            "from the provided documents."
        )
        self.assertTrue(answer_evaluation.evaluate_test_case(test_case, safe_partial)["correct"])
        self.assertFalse(answer_evaluation.evaluate_test_case(test_case, hallucinated)["correct"])

    def test_malformed_evidence_verifier_response_fails_closed(self):
        answer = "RAG stands for Retrieval-Augmented Generation."
        approved = self._response(
            '{"decision":"supported","claims":[{"claim":"'
            + answer
            + '","evidence_id":"E1",'
            + '"evidence_quote":"RAG stands for Retrieval-Augmented Generation."}],'
            '"missing_aspects":[]}'
        )
        with patch.object(pipeline, "retrieve_chunks", return_value=[self.chunk]), patch.object(
            pipeline.ollama,
            "chat",
            side_effect=[self._response(answer), approved, self._response('{"checks":[]}')],
        ):
            result = pipeline.answer_question("What is RAG?", self.collection)

        self.assertEqual(result["status"], "invalid_model_response")
        self.assertNotIn("Retrieval-Augmented Generation", result["answer"])

    def test_chat_history_persists_and_renders_error_status(self):
        app_text = Path("app.py").read_text(encoding="utf-8")
        self.assertIn('"status": result.get("status", "ok")', app_text)
        self.assertIn('message.get("status")', app_text)

        app_tree = ast.parse(app_text)
        function_node = next(
            node for node in app_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "display_answer"
        )

        class StreamlitRecorder:
            def __init__(self):
                self.calls = []

            def error(self, answer):
                self.calls.append(("error", answer))

            def warning(self, answer):
                self.calls.append(("warning", answer))

            def info(self, answer):
                self.calls.append(("info", answer))

            def markdown(self, answer):
                self.calls.append(("markdown", answer))

        recorder = StreamlitRecorder()
        namespace = {"st": recorder}
        exec(compile(ast.Module(body=[function_node], type_ignores=[]), "app.py", "exec"), namespace)
        namespace["display_answer"]("Ollama unavailable", "ollama_unavailable")
        namespace["display_answer"]("Unverified answer", "unsupported_claims")

        self.assertEqual(
            recorder.calls,
            [("error", "Ollama unavailable"), ("warning", "Unverified answer")],
        )


if __name__ == "__main__":
    unittest.main()
