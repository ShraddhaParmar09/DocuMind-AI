
import hashlib
import os
import re
import chromadb
import ollama
import json
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction



# --------------------------------------------------
# 1. ChromaDB setup
# --------------------------------------------------

DEFAULT_COLLECTION_NAME = "document_chunks_multi"


def create_client_collection(path, name=DEFAULT_COLLECTION_NAME):
    """Open a collection and return its client for explicit lifecycle control."""
    client = chromadb.PersistentClient(path=path)
    try:
        embedding_function = SentenceTransformerEmbeddingFunction(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        collection = client.get_or_create_collection(
            name=name,
            embedding_function=embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception:
        client.close()
        raise
    return client, collection


def create_collection(path, name=DEFAULT_COLLECTION_NAME):
    """Open or create a collection under the explicitly supplied database path."""
    _, target_collection = create_client_collection(path, name)
    return target_collection


class _LazyDefaultCollection:
    """Delay opening ./chroma_db until application code actually uses it."""
    def __init__(self):
        self._collection = None

    def _get(self):
        if self._collection is None:
            db_path = os.environ.get("DOCUMIND_CHROMA_PATH") or os.path.join(".", "chroma_db")
            self._collection = create_collection(path=db_path)
        return self._collection

    def __getattr__(self, name):
        return getattr(self._get(), name)


# Kept for backward compatibility with the app and existing scripts. Merely
# importing this module does not open the persistent database.
collection = _LazyDefaultCollection()


def _resolve_collection(target_collection):
    return collection if target_collection is None else target_collection


# --------------------------------------------------
# 2. Document chunking
# --------------------------------------------------


def create_chunks(text_blocks, chunk_size=1000, overlap=150):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size.")

    chunks = []
    current_chunk = ""

    for block in text_blocks:
        block = block.strip()

        if not block:
            continue

        # Split oversized paragraphs into smaller pieces.
        if len(block) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            start = 0

            while start < len(block):
                end = min(start + chunk_size, len(block))

                if end < len(block):
                    # Prefer a word boundary, but always make progress.
                    space_position = block.rfind(" ", start, end)
                    if space_position > start + overlap:
                        end = space_position

                piece = block[start:end].strip()
                if piece:
                    chunks.append(piece)

                if end >= len(block):
                    break

                # Keep a character overlap. Avoid skipping the tail when
                # the block has no later whitespace (for example, a long ID).
                start = max(start + 1, end - overlap)

            continue

        separator = "\n\n" if current_chunk else ""
        candidate = current_chunk + separator + block

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            chunks.append(current_chunk.strip())

            # Keep overlap from the previous chunk.
            overlap_text = current_chunk[-overlap:] if overlap else ""

            # Move overlap start to a word boundary.
            if overlap_text and len(current_chunk) > overlap:
                first_space = overlap_text.find(" ")
                if first_space != -1:
                    overlap_text = overlap_text[first_space + 1:]

            separator = "\n\n" if overlap_text else ""
            current_chunk = overlap_text + separator + block

            # If overlap makes the chunk too large, use the paragraph alone.
            if len(current_chunk) > chunk_size:
                current_chunk = block

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# --------------------------------------------------
# 3. Document indexing
# --------------------------------------------------


def index_document(content, source_name, source_id, target_collection=None):
    """
    Split a document into paragraph-aware chunks and store them
    in ChromaDB while preserving PDF page numbers.
    """

    target_collection = _resolve_collection(target_collection)
    lines = content.splitlines()

    page_sections = []
    current_page = None
    current_lines = []

    # STEP 1: Separate document content by PDF page.
    for line in lines:

        page_match = re.match(
            r"\[PAGE_NUMBER:\s*(\d+)\]",
            line.strip()
        )

        if page_match:

            if current_lines:
                page_sections.append(
                    (current_page, current_lines)
                )

            current_page = int(page_match.group(1))
            current_lines = []

        else:
            current_lines.append(line)

    if current_lines:
        page_sections.append(
            (current_page, current_lines)
        )

    # STEP 2: Handle documents without PDF page markers.
    if not page_sections:

        plain_lines = [
            line for line in lines
            if line.strip()
        ]

        if plain_lines:
            page_sections.append((None, plain_lines))

    chunks = []
    chunk_pages = []

    # STEP 3: Create chunks separately for each page.
    for page_number, page_lines in page_sections:

        page_text = "\n".join(page_lines)

        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", page_text)
            if paragraph.strip()
        ]

        # Fallback when PDF extraction provides no blank lines.
        if not paragraphs:
            paragraphs = [
                line.strip()
                for line in page_lines
                if line.strip()
            ]

        page_chunks = create_chunks(
            paragraphs,
            chunk_size=1000,
            overlap=150
        )

        for chunk in page_chunks:
            chunks.append(chunk)
            chunk_pages.append(page_number)

    # STEP 4: Check whether readable content exists.
    if not chunks:
        print(f"No readable content found in {source_name}.")
        return

    ids = []
    metadatas = []

    # STEP 5: Prepare IDs and metadata.
    for index, chunk in enumerate(chunks):

        chunk_hash = hashlib.sha256(
            f"{source_id}_{index}".encode("utf-8")
        ).hexdigest()

        ids.append(chunk_hash)

        metadata = {
            "source": source_name,
            "source_path": source_id,
            "chunk_index": index
        }

        if chunk_pages[index] is not None:
            metadata["page_number"] = chunk_pages[index]

        metadatas.append(metadata)

    # STEP 6: Insert or update chunks.
    target_collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )

    # STEP 7: Remove outdated chunks belonging to this document.
    existing = target_collection.get(
        where={"source_path": source_id},
        include=["metadatas"]
    )

    current_ids = set(ids)

    stale_ids = [
        existing_id
        for existing_id in existing["ids"]
        if existing_id not in current_ids
    ]

    if stale_ids:
        target_collection.delete(ids=stale_ids)

    print(
        f"Indexed {len(chunks)} chunks from {source_name}."
    )


def prepare_document(file_path, target_collection=None):
    """
    Read and index one local text document.
    """

    with open(file_path, "r", encoding="utf-8-sig") as file:
        content = file.read()

    if not content.strip():
        print(f"No readable content found in {file_path}.")
        return False

    source_name = os.path.basename(file_path)
    source_id = os.path.normcase(os.path.abspath(file_path))

    index_document(
        content=content,
        source_name=source_name,
        source_id=source_id,
        target_collection=target_collection,
    )
    return True


def choose_upload_source_id(file_path, content, indexed_documents):
    """Keep the legacy path ID when free; disambiguate filename collisions."""
    base_id = os.path.normcase(os.path.abspath(file_path))
    existing_ids = {
        item.get("source_path")
        for item in indexed_documents
        if item.get("source_path")
    }
    if base_id not in existing_ids:
        return base_id

    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return f"{base_id}::sha256:{digest}"


def has_readable_content(content):
    """Return whether extracted or decoded document content is indexable."""
    return bool(content and content.strip())


def prepare_documents(file_paths, target_collection=None):
    """
    Index multiple local text documents
    and return the ChromaDB collection.
    """

    for file_path in file_paths:
        prepare_document(file_path, target_collection=target_collection)

    print("\nDocument indexing completed.")
    actual_collection = _resolve_collection(target_collection)
    print("Total chunks in collection:", actual_collection.count())

    return actual_collection



# --------------------------------------------------
# 4. Retrieve ranked chunks for evaluation
# --------------------------------------------------




def retrieve_chunks(query, collection, k=5, similarity_threshold=0.30):
    """
    Retrieve relevant chunks using similarity filtering
    before applying source diversity.
    """

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # Retrieve more candidates than we ultimately need.
    candidate_k = min(max(k * 3, 15), total_chunks)

    results = collection.query(
        query_texts=[query],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"]
    )

    candidates = []

    # STEP 1: Build candidates and filter by similarity.
    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        similarity = 1 - distance

        if similarity < similarity_threshold:
            continue

        candidates.append({
            "id": chunk_id,
            "source": metadata.get("source", "Unknown"),
            "source_path": metadata.get("source_path", ""),
            "chunk_index": metadata.get("chunk_index", -1),
            "page_number": metadata.get("page_number"),
            "text": document,
            "similarity": similarity
        })

    # STEP 2: Group candidates by source.
    source_groups = {}

    for item in candidates:
        source = item["source_path"] or item["source"]
        source_groups.setdefault(source, []).append(item)

    # STEP 3: Select chunks with source diversity.
    retrieved = []

    while len(retrieved) < k:
        added_in_round = False

        for group in source_groups.values():
            if group:
                retrieved.append(group.pop(0))
                added_in_round = True

                if len(retrieved) >= k:
                    break

        if not added_in_round:
            break

    # STEP 4: Restore similarity ranking.
    retrieved.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return retrieved





# --------------------------------------------------
# 5. Answer questions using RAG
# --------------------------------------------------

def _normalize_text(text):
    """Normalize whitespace and capitalization for quote matching."""
    return " ".join(str(text).split()).casefold()


def _is_placeholder_claim(claim):
    """Reject known prompt-example text that does not assert a factual claim."""
    stripped = str(claim).strip()
    if stripped.startswith("<") and stripped.endswith(">"):
        return True
    normalized = _normalize_text(stripped).strip(" .!?\"'")
    return bool(re.fullmatch(
        r"(?:(?:a|the) )?(?:supported )?(?:factual )?(?:claim|statement)(?: from the answer)?",
        normalized,
    ))


def _extract_json_object(text):
    """Extract a JSON object, including when the model adds code fences."""
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError("Validator did not return a JSON object.")

    return json.loads(text[start:end + 1])


def _answer_result(answer, sources=None, status="ok", error=None):
    result = {"answer": answer, "sources": sources or [], "status": status}
    if error:
        result["error"] = error
    return result


def _emit_answer_diagnostics(diagnostics, final_status, callback=None):
    """Emit coarse routine logs and detailed diagnostics only to opt-in callers."""
    diagnostics["final_response_status"] = final_status
    routine_diagnostics = {
        key: value for key, value in diagnostics.items()
        if key not in {
            "candidate_associations",
            "verifier_diagnostics",
            "validator_diagnostics",
            "recheck_diagnostics",
            "fallback_diagnostics",
        }
    }
    print("RAG_VALIDATION_DIAGNOSTICS " + json.dumps(routine_diagnostics, sort_keys=True))
    if callback is not None:
        try:
            callback(json.loads(json.dumps(diagnostics)))
        except Exception as callback_error:
            # Evaluation instrumentation must never change answer behavior.
            print("RAG_DIAGNOSTICS_CALLBACK_ERROR " + type(callback_error).__name__)


def _is_connection_error(error):
    name = type(error).__name__.casefold()
    message = str(error).casefold()
    return (
        isinstance(error, (ConnectionError, TimeoutError, OSError))
        or any(token in name for token in ("connecterror", "connectionerror", "timeout"))
        or any(
            token in message
            for token in (
                "connection refused",
                "actively refused",
                "failed to connect",
                "connection error",
                "connection reset",
                "no such host",
            )
        )
    )


def _resolve_claim_evidence(evidence_id, evidence_quote, evidence_chunks):
    """Return a uniquely identified chunk and a safe rejection reason."""
    normalized_quote = _normalize_text(evidence_quote)
    if not normalized_quote:
        return None, "empty_quote"

    matches = []
    for item in evidence_chunks:
        normalized_text = _normalize_text(item["text"])
        occurrences = 0
        offset = 0
        while True:
            found_at = normalized_text.find(normalized_quote, offset)
            if found_at < 0:
                break
            occurrences += 1
            offset = found_at + 1
        if occurrences:
            matches.append((item, occurrences))

    if not matches:
        return None, "quote_not_found"
    if len(matches) != 1 or matches[0][1] != 1:
        return None, "ambiguous_quote"

    matched_item = matches[0][0]
    if matched_item["evidence_id"] != evidence_id:
        return None, "evidence_id_mismatch"
    if not matched_item.get("source_path") or not matched_item.get("source"):
        return None, "missing_source_identity"
    if not isinstance(matched_item.get("chunk_index"), int) or matched_item["chunk_index"] < 0:
        return None, "invalid_chunk_index"
    if not matched_item.get("id"):
        return None, "missing_chunk_id"

    return matched_item, None


def _find_claim_evidence(evidence_id, evidence_quote, evidence_chunks):
    """Resolve an exact, unambiguous quote to one identifiable retrieved chunk."""
    matched_item, _ = _resolve_claim_evidence(
        evidence_id, evidence_quote, evidence_chunks
    )
    return matched_item


def answer_question(
    query,
    collection,
    k=5,
    similarity_threshold=0.30,
    diagnostics_callback=None,
):
    """
    Generate an answer from retrieved documents and validate
    each factual claim against relevant document evidence.

    Possible validation outcomes:
    - supported: all factual claims are supported.
    - partial: supported claims are answered and missing parts identified.
    - insufficient_context: the retrieved context cannot answer the question.
    - unsupported: one or more claims are not supported.
    """

    refusal = (
        "The provided documents do not contain enough "
        "information to answer this question."
    )
    diagnostics = {
        "initial_validator_decision": None,
        "initial_candidate_count": 0,
        "recheck_decision": None,
        "recheck_candidate_count": 0,
        "fallback_extractor_called": False,
        "fallback_candidate_count": 0,
        "candidate_claim_count": 0,
        "quote_chunk_rejections": {},
        "verifier_calls": 0,
        "verifier_decisions": [],
        "approved_claim_count": 0,
        "candidate_associations": [],
    }
    if diagnostics_callback is not None:
        diagnostics["validator_diagnostics"] = {
            "prompt": None,
            "raw_response_content": None,
            "parsed_decision": None,
            "reason": None,
            "missing_aspects": None,
            "quote_validity": None,
            "json_parse_success": None,
            "error": None,
        }
        diagnostics["recheck_diagnostics"] = {
            "called": False,
            "prompt": None,
            "raw_response_content": None,
            "parsed_decision": None,
            "reason": None,
            "candidate_count": 0,
            "json_parse_success": None,
            "error": None,
        }
        diagnostics["fallback_diagnostics"] = {
            "called": False,
            "prompt": None,
            "raw_response_content": None,
            "parsed_result": None,
            "parsed_decision": None,
            "reason": None,
            "candidate_count": 0,
            "missing_aspects": None,
            "json_parse_success": None,
            "error": None,
        }
        diagnostics["verifier_diagnostics"] = {
            "prompt": None,
            "request_payload": None,
            "raw_response_content": None,
            "json_parse_success": None,
            "json_parse_result": None,
            "schema_validation_success": None,
            "schema_failure_reason": None,
            "candidate_ids_expected": [],
            "candidate_ids_received": [],
            "final_candidate_decisions": {},
            "rejection_reasons": {},
        }

    def finish(answer, status, sources=None, error=None):
        _emit_answer_diagnostics(diagnostics, status, diagnostics_callback)
        return _answer_result(answer, sources=sources, status=status, error=error)

    # STEP 1: Check collection.
    if collection.count() == 0:
        return finish(refusal, status="insufficient_evidence")

    # STEP 2: Retrieve relevant chunks.
    retrieved = retrieve_chunks(
        query=query,
        collection=collection,
        k=k,
        similarity_threshold=similarity_threshold
    )

    if not retrieved:
        return finish(refusal, status="insufficient_evidence")

    # STEP 3: Build context and citations.
    context = "\n\n".join(
        item["text"] for item in retrieved
    )

    sources = [
        {
            "source": item["source"],
            "source_path": item.get("source_path", ""),
            "id": item.get("id", ""),
            "chunk_index": item["chunk_index"],
            "page_number": item.get("page_number"),
            "similarity": item["similarity"],
            "text": item["text"]
        }
        for item in retrieved
    ]

    evidence_chunks = []
    for index, item in enumerate(retrieved, start=1):
        if (
            item.get("id")
            and item.get("source") not in (None, "", "Unknown")
            and item.get("source_path")
            and isinstance(item.get("chunk_index"), int)
            and item["chunk_index"] >= 0
        ):
            evidence_chunks.append({
                "evidence_id": f"E{index}",
                "id": item["id"],
                "source": item["source"],
                "source_path": item["source_path"],
                "chunk_index": item["chunk_index"],
                "page_number": item.get("page_number"),
                "text": item["text"],
            })

    if not evidence_chunks:
        return finish(
            "The provided documents do not contain enough information to answer this question.",
            status="insufficient_evidence",
        )

    validation_context = "\n\n".join(
        f"[EVIDENCE_ID: {item['evidence_id']} | SOURCE: {item['source']} | "
        f"CHUNK: {item['chunk_index']} | PAGE: {item.get('page_number')}]\n"
        f"{item['text']}"
        for item in evidence_chunks
    )

    # STEP 4: Generate an answer.
    generation_prompt = f"""
You are DocuMind AI, a document-based question-answering assistant.

Answer the user's question using ONLY the document context below.

Rules:

1. Use only facts explicitly supported by the context.
2. Never use outside knowledge.
3. Do not guess or invent missing facts.
4. Answer in simple, direct language.
5. If the context supports the entire answer, answer it completely.
6. If the context supports only part of the question:
   - Answer the supported part.
   - Clearly identify the part that is not available.
   - Do not guess the missing information.
7. If none of the requested information is available, respond exactly:
   "{refusal}"
8. Do not claim that information is missing if it is actually present.
9. Do not add unrelated facts.

Document context:
{context}

User question:
{query}

Answer:
"""

    try:
        response = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": generation_prompt
                }
            ]
        )

        answer = response["message"]["content"].strip()

        if not answer:
            return finish(
                "The language model returned an empty response.",
                status="invalid_model_response",
                error="Empty generation response",
            )

        if not isinstance(answer, str):
            return finish(
                "The language model returned an invalid response.",
                status="invalid_model_response",
                error="Generation content was not text",
            )

    except Exception as error:
        print("Generation error:", error)
        if _is_connection_error(error):
            return finish(
                "DocuMind could not connect to Ollama. Check that Ollama is running and try again.",
                status="ollama_unavailable",
                error=str(error),
            )
        if isinstance(error, (KeyError, TypeError, AttributeError)):
            return finish(
                "The language model returned an invalid response.",
                status="invalid_model_response",
                error=str(error),
            )
        return finish(
            "Ollama could not complete the request.",
            status="ollama_error",
            error=str(error),
        )

    # STEP 5: Validate the answer and its evidence.
    #
    # The validator must identify individual factual claims.
    # Every claim must have an exact quotation that supports it.
    # A quotation merely existing in the context is not sufficient:
    # the validator must also judge whether it supports the claim.

    validation_prompt = f"""
You are a strict evidence-based validator for DocuMind AI.

Your job is to check whether the generated answer is supported
by the supplied document context.

Use ONLY the document context. Do not use your pretrained knowledge
or outside facts.

Evaluate the answer carefully.

RULES:

1. Break the generated answer into individual factual claims.

2. For EVERY factual claim, copy its exact sentence or fragment
   from the generated answer into "claim". Do not paraphrase it.
3. Select the exact EVIDENCE_ID of the single retrieved chunk that
   contains the supporting quotation (one EVIDENCE_ID per claim).
4. Identify the shortest relevant, exact, contiguous quotation from
   that specific chunk that directly supports the copied claim. Use
   one quote per claim. The quote must entail the claim, not merely
   mention a related subject.

5. The quotation must be relevant to the claim.
   A quotation that merely exists somewhere in the context but
   discusses a different subject is NOT valid evidence.

6. Do not accept a claim based on a vaguely related quotation.

7. A claim may be a fragment, but it must be copied verbatim from
   the generated answer.

8. If even one important factual claim is unsupported, use
   "unsupported".

9. If the answer correctly answers some parts of the question but
   explicitly identifies other parts as missing, use "partial".
   Every factual claim in the answered portion must still be supported.

10. If the answer provides no factual answer because the requested
   information is genuinely absent from the supplied context,
   use "insufficient_context".

11. Do not accept a refusal when the requested information is
   actually present in the context.

12. Do not treat the absence of a fact from one unrelated quotation
    as proof that the fact is absent from the context.
    Examine the full context for relevant information.

13. A refusal or missing-information statement is not itself a
    factual answer about the world. Judge whether the requested
    information is available in the supplied context.

14. For every supported factual claim, return the shortest relevant,
    exact, contiguous quotation from one chunk. Never invent,
    paraphrase inside quotation marks, modify a quotation, or combine
    separate passages into a fabricated quotation.

15. Return only claims directly supported by the supplied evidence.
    If a claim has no directly supporting quotation, omit it from
    "claims" and list the unsupported or missing aspect in
    "missing_aspects" rather than guessing.

Return ONLY valid JSON with this structure:

{{
    "decision": "supported",
    "reason": "All factual claims are supported.",
    "claims": [
        {{
            "claim": "A factual claim from the answer.",
            "evidence_id": "E1",
            "evidence_quote": "Exact quotation from that retrieved chunk."
        }}
    ],
    "missing_aspects": []
}}

Allowed decision values:

- "supported": The complete answer is supported.
- "partial": Some requested parts are supported and other parts
  are explicitly identified as missing.
- "insufficient_context": The requested information is not available
  in the supplied context.
- "unsupported": The answer contains unsupported or incorrect claims.

For "partial", list the missing parts in missing_aspects.

For "insufficient_context", claims should be an empty list and
missing_aspects should explain what information is missing.

For "unsupported", explain the problem in reason.

Labeled retrieved evidence:
{validation_context}

User question:
{query}

Generated answer:
{answer}

Validation JSON:
"""

    try:
        if diagnostics_callback is not None:
            diagnostics["validator_diagnostics"]["prompt"] = validation_prompt
        validation_response = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": validation_prompt
                }
            ],
            format="json"
        )

        raw_content = validation_response["message"]["content"]
        if diagnostics_callback is not None:
            diagnostics["validator_diagnostics"]["raw_response_content"] = (
                raw_content if isinstance(raw_content, str) else repr(raw_content)
            )
        if not isinstance(raw_content, str) or not raw_content.strip():
            if diagnostics_callback is not None:
                diagnostics["validator_diagnostics"]["json_parse_success"] = False
                diagnostics["validator_diagnostics"]["error"] = "empty_or_non_text_response"
            return finish(
                "The answer validator returned an invalid response.",
                status="invalid_model_response",
                error="Empty or non-text validation response",
            )
        raw_validation = raw_content.strip()

        try:
            initial_validation_result = _extract_json_object(raw_validation)
        except Exception as parse_error:
            if diagnostics_callback is not None:
                diagnostics["validator_diagnostics"]["json_parse_success"] = False
                diagnostics["validator_diagnostics"]["error"] = (
                    f"{type(parse_error).__name__}: {parse_error}"
                )
            raise
        if not isinstance(initial_validation_result, dict):
            if diagnostics_callback is not None:
                diagnostics["validator_diagnostics"]["json_parse_success"] = True
                diagnostics["validator_diagnostics"]["error"] = "invalid_json_structure"
            raise ValueError("Validator returned an invalid JSON structure.")

        initial_decision = initial_validation_result.get("decision")
        initial_claims = initial_validation_result.get("claims", [])
        diagnostics["initial_validator_decision"] = initial_decision
        diagnostics["initial_candidate_count"] = (
            len(initial_claims) if isinstance(initial_claims, list) else 0
        )
        if diagnostics_callback is not None:
            v_trace = diagnostics["validator_diagnostics"]
            v_trace["json_parse_success"] = True
            v_trace["parsed_decision"] = initial_decision
            v_trace["reason"] = initial_validation_result.get("reason")
            v_trace["missing_aspects"] = initial_validation_result.get("missing_aspects")
        validation_results = [initial_validation_result]

        # Recheck partial answers when the first validator misses
        # supported claims or provides quotations that do not exist.
        if isinstance(initial_validation_result, dict):

            first_decision = initial_decision
            first_claims = initial_claims

            first_quotes_valid = (
                isinstance(first_claims, list)
                and len(first_claims) > 0
                and all(
                    isinstance(item, dict)
                    and bool(str(item.get("claim", "")).strip())
                    and bool(str(item.get("evidence_quote", "")).strip())
                    and _find_claim_evidence(
                        item.get("evidence_id"),
                        str(item.get("evidence_quote", "")).strip(),
                        evidence_chunks,
                    ) is not None
                    and _normalize_text(
                        str(item.get("claim", "")).strip()
                    ) in _normalize_text(answer)
                    for item in first_claims
                )
            )
            if diagnostics_callback is not None:
                diagnostics["validator_diagnostics"]["quote_validity"] = first_quotes_valid

            needs_recheck = (
                first_decision == "unsupported"
                or (
                    first_decision in ("partial", "insufficient_context")
                    and not first_quotes_valid
                )
            )

            if needs_recheck:

                partial_recheck_prompt = f"""
You are an evidence extraction assistant.

Re-examine the generated answer carefully.

Your task is to identify factual statements in the answer that
are directly supported by the document context.

IMPORTANT RULES:

1. Read the complete generated answer.
2. Identify every factual statement that answers the user's question.
3. Do not ignore a supported statement just because another part
   of the question is unanswered.
4. For each supported statement, copy its exact sentence or fragment
   from the generated answer into "claim". Never paraphrase it.
5. Choose the exact EVIDENCE_ID of the single chunk containing the quote
   (one EVIDENCE_ID and one quote per claim). The quote must entail the claim.
6. Copy the shortest relevant, exact, contiguous quotation character-for-character
   from that chunk. Never paraphrase inside quotation marks, never combine separate
   passages into a fabricated quotation, and do not add explanations such as
   "From the context".
7. Return only claims directly supported by the supplied evidence. Do not invent
   claims or use outside knowledge.
8. Statements saying that information is missing are not factual
   claims about the world.
9. Leave unsupported or unanswered parts of the question out of claims and list
   them in missing_aspects rather than guessing.
10. If at least one requested factual statement is supported and
   another requested part is missing, use "partial".
11. If some claims are supported but other answer claims are unsupported
    or unavailable, use "partial" and list the unverified aspects.
12. If no requested factual statement is supported, use
    "insufficient_context".

Return ONLY valid JSON in this structure:

{{
    "decision": "partial",
    "reason": "Some requested information is supported and other information is missing.",
    "claims": [
        {{
            "claim": "Supported factual statement.",
        "evidence_id": "E1",
        "evidence_quote": "Exact quotation copied from that chunk."
        }}
    ],
    "missing_aspects": [
        "Requested information that is unavailable."
    ]
}}

Labeled retrieved evidence:
{validation_context}

User question:
{query}

Generated answer:
{answer}

JSON:
"""

                if diagnostics_callback is not None:
                    r_trace = diagnostics["recheck_diagnostics"]
                    r_trace["called"] = True
                    r_trace["prompt"] = partial_recheck_prompt
                try:
                    recheck_response = ollama.chat(
                        model="qwen2.5:3b",
                        messages=[
                            {
                                "role": "user",
                                "content": partial_recheck_prompt
                            }
                        ],
                        format="json"
                    )

                    recheck_content = recheck_response["message"]["content"]
                    if diagnostics_callback is not None:
                        diagnostics["recheck_diagnostics"]["raw_response_content"] = (
                            recheck_content
                            if isinstance(recheck_content, str)
                            else repr(recheck_content)
                        )
                    rechecked_result = _extract_json_object(recheck_content)
                    if diagnostics_callback is not None:
                        diagnostics["recheck_diagnostics"]["json_parse_success"] = True

                    if (
                        isinstance(rechecked_result, dict)
                        and rechecked_result.get("decision") in (
                            "supported", "partial", "insufficient_context", "unsupported"
                        )
                        and isinstance(rechecked_result.get("claims", []), list)
                    ):
                        validation_results.append(rechecked_result)
                        diagnostics["recheck_decision"] = rechecked_result["decision"]
                        diagnostics["recheck_candidate_count"] = len(
                            rechecked_result.get("claims", [])
                        )
                        if diagnostics_callback is not None:
                            r_trace = diagnostics["recheck_diagnostics"]
                            r_trace["parsed_decision"] = rechecked_result["decision"]
                            r_trace["reason"] = rechecked_result.get("reason")
                            r_trace["candidate_count"] = len(
                                rechecked_result.get("claims", [])
                            )
                    else:
                        diagnostics["recheck_error"] = "malformed_response"
                        if diagnostics_callback is not None:
                            diagnostics["recheck_diagnostics"]["error"] = "malformed_response"
                except Exception as recheck_error:
                    # Keep the initial validator claims available for mapping
                    # and independent verification if this optional recheck fails.
                    diagnostics["recheck_error"] = type(recheck_error).__name__
                    if diagnostics_callback is not None:
                        r_trace = diagnostics["recheck_diagnostics"]
                        if r_trace["json_parse_success"] is None:
                            r_trace["json_parse_success"] = False
                        r_trace["error"] = f"{type(recheck_error).__name__}: {recheck_error}"

        supported_decisions = {
            "supported", "partial", "insufficient_context", "unsupported"
        }
        for result in validation_results:
            if result.get("decision") not in supported_decisions:
                raise ValueError("Validator returned an unknown decision.")
            if not isinstance(result.get("claims", []), list):
                raise ValueError("Validator claims must be a list.")

        decisions = [result["decision"] for result in validation_results]
        missing_aspects = [
            aspect
            for result in validation_results
            for aspect in (result.get("missing_aspects", []) if isinstance(
                result.get("missing_aspects", []), list
            ) else [])
        ]
        decision = validation_results[-1]["decision"]
        reason = validation_results[-1].get("reason", "")

        # Claims from each response remain separate, untrusted candidates.
        claim_candidates = []
        for result in validation_results:
            for claim_item in result.get("claims", []):
                claim_candidates.append((claim_item, "generated_answer"))

        original_answer_normalized = _normalize_text(answer)
        recovery_needed = (
            any(item in ("partial", "insufficient_context", "unsupported") for item in decisions)
            or original_answer_normalized == _normalize_text(refusal)
            or "could not be answered from the provided documents" in original_answer_normalized
        )

        # The recovery extractor may propose a claim not present in the first
        # generated answer or omitted by an earlier partial validation. It cannot
        # approve claims; the same exact quote association and independent
        # verifier remain mandatory below.
        if recovery_needed:
            diagnostics["fallback_extractor_called"] = True
            fallback_format_example = json.dumps({
                "decision": "partial",
                "claims": [{
                    "claim": "<concise answer to a supported part of the question>",
                    "evidence_id": "<E1 or another matching EVIDENCE_ID>",
                    "evidence_quote": "<exact contiguous quotation from that chunk>",
                }],
                "missing_aspects": ["<unanswered part of the question, if any>"],
            }, ensure_ascii=False)
            fallback_prompt = f"""
You are a document evidence extraction assistant.

Review the user's question and ALL labeled retrieved evidence (not just the first chunk).
The previous answer or validator may have missed a supported part. Identify each distinct
part of the question that ANY labeled chunk directly answers, even if the original
generated answer omitted it or other parts are missing. Do not use outside knowledge.

For every proposed claim:
- Write one concise factual statement answering a requested part.
- Select the exact EVIDENCE_ID of the single chunk containing the quote (one quote per claim).
- Copy the shortest relevant, exact, contiguous quotation from that same chunk
  that directly supports the claim. Never paraphrase inside quotation marks
  and never combine separate passages into a fabricated quotation.
- Return only claims directly supported by the supplied evidence. Do not
  propose a claim if the quote does not entail it.

Use decision "partial" when some requested parts are supported and others
are absent. Use "supported" only if all requested parts are supported. Use
"insufficient_context" and an empty claims list if none are supported.
Leave unsupported aspects out of claims and list them in missing_aspects rather
than guessing. Missing aspects are descriptive only and must not be treated as claims.

Return JSON only using this schema (replace angle-bracket placeholders with real evidence, or return an empty claims list if unsupported):
{fallback_format_example}

Labeled evidence:
{validation_context}

Question:
{query}

Original generated answer (untrusted; use only to understand what was attempted):
{answer}
"""
            if diagnostics_callback is not None:
                f_trace = diagnostics["fallback_diagnostics"]
                f_trace["called"] = True
                f_trace["prompt"] = fallback_prompt
            try:
                fallback_response = ollama.chat(
                    model="qwen2.5:3b",
                    messages=[{"role": "user", "content": fallback_prompt}],
                    format="json",
                )
                fallback_content = fallback_response["message"]["content"]
                if diagnostics_callback is not None:
                    diagnostics["fallback_diagnostics"]["raw_response_content"] = (
                        fallback_content
                        if isinstance(fallback_content, str)
                        else repr(fallback_content)
                    )
                fallback_result = _extract_json_object(fallback_content)
                if diagnostics_callback is not None:
                    diagnostics["fallback_diagnostics"]["json_parse_success"] = True
                    diagnostics["fallback_diagnostics"]["parsed_result"] = fallback_result
                if (
                    isinstance(fallback_result, dict)
                    and fallback_result.get("decision") in supported_decisions
                    and isinstance(fallback_result.get("claims", []), list)
                    and not (
                        fallback_result.get("decision") == "insufficient_context"
                        and fallback_result.get("claims")
                    )
                ):
                    diagnostics["fallback_candidate_count"] = len(
                        fallback_result.get("claims", [])
                    )
                    if diagnostics_callback is not None:
                        f_trace = diagnostics["fallback_diagnostics"]
                        f_trace["parsed_decision"] = fallback_result.get("decision")
                        f_trace["reason"] = fallback_result.get("reason")
                        f_trace["candidate_count"] = diagnostics["fallback_candidate_count"]
                        f_trace["missing_aspects"] = fallback_result.get("missing_aspects")
                    validation_results.append(fallback_result)
                    decisions.append(fallback_result["decision"])
                    if isinstance(fallback_result.get("missing_aspects"), list):
                        missing_aspects.extend(fallback_result["missing_aspects"])
                    claim_candidates.extend(
                        (claim_item, "evidence_extractor")
                        for claim_item in fallback_result.get("claims", [])
                    )
                else:
                    diagnostics["fallback_error"] = "malformed_response"
                    if diagnostics_callback is not None:
                        diagnostics["fallback_diagnostics"]["error"] = "malformed_response"
            except Exception as fallback_error:
                diagnostics["fallback_error"] = type(fallback_error).__name__
                if diagnostics_callback is not None:
                    f_trace = diagnostics["fallback_diagnostics"]
                    if f_trace["json_parse_success"] is None:
                        f_trace["json_parse_success"] = False
                    f_trace["error"] = f"{type(fallback_error).__name__}: {fallback_error}"

        # Resolve every quote to exactly one identified retrieved chunk.
        # Claims with missing, ambiguous, or mismatched evidence are dropped.
        verifier_candidates = []
        rejected_claim_count = 0
        diagnostics["candidate_claim_count"] = len(claim_candidates)
        rejection_reasons = diagnostics["quote_chunk_rejections"]
        seen_candidate_keys = set()

        for claim_index, (claim_item, origin) in enumerate(claim_candidates, start=1):
            candidate_id = f"{origin[:1].upper()}{claim_index}"
            association = {
                "candidate_id": candidate_id,
                "evidence_chunk_id": None,
                "quote_match_outcome": "not_checked",
                "rejection_reason": None,
                "independent_verifier_called": False,
            }
            if diagnostics_callback is not None:
                association.update({
                    "candidate_origin": origin,
                    "claim_text": (
                        claim_item.get("claim")
                        if isinstance(claim_item, dict) else None
                    ),
                    "candidate_evidence_id": (
                        claim_item.get("evidence_id")
                        if isinstance(claim_item, dict) else None
                    ),
                    "candidate_quote_text": (
                        claim_item.get("evidence_quote")
                        if isinstance(claim_item, dict) else None
                    ),
                    "matched_source_name": None,
                    "matched_chunk_index": None,
                    "matched_page_number": None,
                    "evidence_id_consistency": None,
                    "verifier_claim_id": None,
                    "final_verifier_decision": None,
                    "final_inclusion_status": None,
                    "final_reason": None,
                })
            diagnostics["candidate_associations"].append(association)

            def _reject_candidate(reason_code, count_rejection=True):
                nonlocal rejected_claim_count
                association["rejection_reason"] = reason_code
                if diagnostics_callback is not None:
                    association["final_inclusion_status"] = "rejected"
                    association["final_reason"] = reason_code
                if count_rejection:
                    rejected_claim_count += 1
                    rejection_reasons[reason_code] = rejection_reasons.get(reason_code, 0) + 1

            if not isinstance(claim_item, dict):
                _reject_candidate("malformed_claim")
                continue

            claim_text = claim_item.get("claim")
            evidence_id = claim_item.get("evidence_id")
            evidence_quote = claim_item.get("evidence_quote")

            if not all(isinstance(value, str) and value.strip() for value in (
                claim_text, evidence_id, evidence_quote
            )):
                association["quote_match_outcome"] = "malformed_input"
                _reject_candidate("missing_claim_fields")
                continue

            claim_text = claim_text.strip()
            evidence_quote = evidence_quote.strip()
            evidence, rejection_reason = _resolve_claim_evidence(
                evidence_id.strip(), evidence_quote, evidence_chunks
            )
            if evidence is not None:
                association["evidence_chunk_id"] = evidence.get("id")
                association["quote_match_outcome"] = "exact_unique_match"
                if diagnostics_callback is not None:
                    association["matched_source_name"] = evidence.get("source")
                    association["matched_chunk_index"] = evidence.get("chunk_index")
                    association["matched_page_number"] = evidence.get("page_number")
                    association["evidence_id_consistency"] = True
            elif rejection_reason == "evidence_id_mismatch":
                # Preserve the actual uniquely matched chunk identity in evaluation-safe diagnostics.
                normalized_quote = _normalize_text(evidence_quote)
                matching_items = [
                    item for item in evidence_chunks
                    if normalized_quote and normalized_quote in _normalize_text(item["text"])
                ]
                if len(matching_items) == 1:
                    association["evidence_chunk_id"] = matching_items[0].get("id")
                    if diagnostics_callback is not None:
                        association["matched_source_name"] = matching_items[0].get("source")
                        association["matched_chunk_index"] = matching_items[0].get("chunk_index")
                        association["matched_page_number"] = matching_items[0].get("page_number")
                association["quote_match_outcome"] = "exact_match_wrong_id"
                if diagnostics_callback is not None:
                    association["evidence_id_consistency"] = False
            else:
                association["quote_match_outcome"] = rejection_reason or "rejected"

            if (
                origin == "generated_answer"
                and _normalize_text(claim_text) not in original_answer_normalized
            ):
                _reject_candidate("claim_not_in_generated_answer")
                continue

            if evidence is None:
                _reject_candidate(rejection_reason)
                continue

            if _is_placeholder_claim(claim_text):
                association["rejection_reason"] = "vague_placeholder_claim"
                if diagnostics_callback is not None:
                    association["final_inclusion_status"] = "rejected"
                    association["final_reason"] = "vague_placeholder_claim"
                rejected_claim_count += 1
                continue

            candidate_key = _normalize_text(claim_text).rstrip(".!? ")
            if candidate_key in seen_candidate_keys:
                _reject_candidate("duplicate_candidate", count_rejection=False)
                continue
            seen_candidate_keys.add(candidate_key)

            verifier_claim_id = f"C{len(verifier_candidates) + 1}"
            association["verifier_claim_id"] = verifier_claim_id
            verifier_candidates.append({
                "claim_id": verifier_claim_id,
                "claim": claim_text,
                "id": evidence["id"],
                "evidence_id": evidence["evidence_id"],
                "evidence_quote": evidence_quote,
                "source": evidence["source"],
                "source_path": evidence["source_path"],
                "chunk_index": evidence["chunk_index"],
                "page_number": evidence.get("page_number"),
                "evidence_text": evidence["text"],
            })
            association["independent_verifier_called"] = True

        verified_claims = []
        if verifier_candidates:
            verifier_prompt = f"""
You are an independent claim-to-evidence verifier.
For each candidate, decide whether its specific evidence chunk directly
supports the claim. Do not use any other chunk, outside knowledge, or
the fact that the quote exists as a substitute for entailment.
If the evidence is merely related, ambiguous, or insufficient, set
supported to false. Check every candidate exactly once.

Return JSON only:
{{"checks":[{{"claim_id":"C1","evidence_id":"E1","supported":true}}]}}

Candidates:
{json.dumps(verifier_candidates, ensure_ascii=False)}
"""
            verifier_messages = [{"role": "user", "content": verifier_prompt}]
            if diagnostics_callback is not None:
                diagnostics["verifier_diagnostics"]["prompt"] = verifier_prompt
                diagnostics["verifier_diagnostics"]["request_payload"] = {
                    "model": "qwen2.5:3b",
                    "messages": verifier_messages,
                    "format": "json",
                }
                diagnostics["verifier_diagnostics"]["candidate_ids_expected"] = [
                    item["claim_id"] for item in verifier_candidates
                ]
            diagnostics["verifier_calls"] += 1
            verifier_response = ollama.chat(
                model="qwen2.5:3b",
                messages=verifier_messages,
                format="json",
            )
            verifier_content = verifier_response["message"]["content"]
            if diagnostics_callback is not None:
                diagnostics["verifier_diagnostics"]["raw_response_content"] = (
                    verifier_content
                    if isinstance(verifier_content, str)
                    else repr(verifier_content)
                )
            if not isinstance(verifier_content, str) or not verifier_content.strip():
                if diagnostics_callback is not None:
                    trace = diagnostics["verifier_diagnostics"]
                    trace["json_parse_success"] = False
                    trace["schema_validation_success"] = False
                    trace["schema_failure_reason"] = "empty_or_non_text_response"
                raise ValueError("Evidence verifier returned an empty response.")

            try:
                verifier_result = _extract_json_object(verifier_content)
            except Exception as parse_error:
                if diagnostics_callback is not None:
                    trace = diagnostics["verifier_diagnostics"]
                    trace["json_parse_success"] = False
                    trace["schema_validation_success"] = False
                    trace["schema_failure_reason"] = (
                        f"json_parse_error: {type(parse_error).__name__}: {parse_error}"
                    )
                raise
            if diagnostics_callback is not None:
                trace = diagnostics["verifier_diagnostics"]
                trace["json_parse_success"] = True
                trace["json_parse_result"] = verifier_result

            checks = verifier_result.get("checks") if isinstance(verifier_result, dict) else None
            received_ids = (
                [check.get("claim_id") if isinstance(check, dict) else None for check in checks]
                if isinstance(checks, list) else []
            )
            if diagnostics_callback is not None:
                diagnostics["verifier_diagnostics"]["candidate_ids_received"] = received_ids
            if not isinstance(checks, list) or len(checks) != len(verifier_candidates):
                if diagnostics_callback is not None:
                    reason = (
                        "checks_not_a_list"
                        if not isinstance(checks, list)
                        else f"check_count_mismatch: expected {len(verifier_candidates)}, received {len(checks)}"
                    )
                    trace = diagnostics["verifier_diagnostics"]
                    trace["schema_validation_success"] = False
                    trace["schema_failure_reason"] = reason
                raise ValueError("Evidence verifier returned malformed checks.")

            expected_ids = {item["claim_id"]: item for item in verifier_candidates}
            seen_ids = set()
            validated_checks = []
            for check in checks:
                if not isinstance(check, dict):
                    if diagnostics_callback is not None:
                        trace = diagnostics["verifier_diagnostics"]
                        trace["schema_validation_success"] = False
                        trace["schema_failure_reason"] = "check_item_not_an_object"
                    raise ValueError("Evidence verifier returned a malformed check.")
                claim_id = check.get("claim_id")
                candidate = (
                    expected_ids.get(claim_id)
                    if isinstance(claim_id, str) else None
                )
                if not isinstance(claim_id, str):
                    failure_reason = "candidate_id_not_string"
                elif candidate is None:
                    failure_reason = "unknown_candidate_id"
                elif claim_id in seen_ids:
                    failure_reason = "duplicate_candidate_id"
                elif check.get("evidence_id") != candidate["evidence_id"]:
                    failure_reason = "evidence_id_mismatch"
                elif not isinstance(check.get("supported"), bool):
                    failure_reason = "supported_not_boolean"
                else:
                    failure_reason = None
                if failure_reason:
                    if diagnostics_callback is not None:
                        trace = diagnostics["verifier_diagnostics"]
                        trace["schema_validation_success"] = False
                        trace["schema_failure_reason"] = failure_reason
                    raise ValueError("Evidence verifier returned inconsistent checks.")
                seen_ids.add(claim_id)
                validated_checks.append((candidate, check))

            if seen_ids != set(expected_ids):
                if diagnostics_callback is not None:
                    trace = diagnostics["verifier_diagnostics"]
                    trace["schema_validation_success"] = False
                    trace["schema_failure_reason"] = "candidate_check_missing"
                raise ValueError("Evidence verifier omitted a candidate claim.")
            if diagnostics_callback is not None:
                diagnostics["verifier_diagnostics"]["schema_validation_success"] = True

            # Apply verifier decisions only after the complete response passes
            # cardinality and identity checks, so malformed output cannot leave
            # partial approvals in the evaluation trace.
            for candidate, check in validated_checks:
                claim_id = check["claim_id"]
                final_decision = "approved" if check["supported"] is True else "rejected"
                association = next(
                    (entry for entry in diagnostics["candidate_associations"]
                     if entry.get("verifier_claim_id") == claim_id),
                    None,
                )
                if diagnostics_callback is not None:
                    diagnostics["verifier_diagnostics"]["final_candidate_decisions"][claim_id] = final_decision
                    if association is not None:
                        association["final_verifier_decision"] = final_decision
                if check["supported"] is True:
                    verified_claims.append(candidate)
                    diagnostics["verifier_decisions"].append({
                        "claim_id": claim_id,
                        "decision": "approved",
                    })
                    if association is not None:
                        association["verifier_decision"] = "approved"
                        if diagnostics_callback is not None:
                            association["final_inclusion_status"] = "included"
                            association["final_reason"] = "approved_by_verifier"
                else:
                    rejected_claim_count += 1
                    diagnostics["verifier_decisions"].append({
                        "claim_id": claim_id,
                        "decision": "rejected",
                    })
                    if diagnostics_callback is not None:
                        diagnostics["verifier_diagnostics"]["rejection_reasons"][claim_id] = (
                            "independent_verifier_rejected"
                        )
                    if association is not None:
                        association["verifier_decision"] = "rejected"
                        association["rejection_reason"] = "independent_verifier_rejected"
                        if diagnostics_callback is not None:
                            association["final_inclusion_status"] = "rejected"
                            association["final_reason"] = "independent_verifier_rejected"

        diagnostics["approved_claim_count"] = len(verified_claims)

    except Exception as error:
        print("Validation error:", error)
        if diagnostics_callback is not None:
            if (
                diagnostics["verifier_calls"] > 0
                and diagnostics["verifier_diagnostics"]["schema_validation_success"] is None
            ):
                diagnostics["verifier_diagnostics"]["schema_validation_success"] = False
                diagnostics["verifier_diagnostics"]["schema_failure_reason"] = (
                    f"{type(error).__name__}: {error}"
                )
            elif diagnostics["validator_diagnostics"]["error"] is None:
                diagnostics["validator_diagnostics"]["error"] = (
                    f"{type(error).__name__}: {error}"
                )

        # Fail closed: never return an unvalidated answer.
        if _is_connection_error(error):
            return finish(
                "DocuMind could not connect to Ollama while validating the answer.",
                status="ollama_unavailable",
                error=str(error),
            )
        return finish(
            "The answer validator returned an invalid response.",
            status="invalid_model_response",
            error=str(error),
        )

    # STEP 6: Construct output only from independently verified claims.
    if not verified_claims:
        refusal_status = (
            "insufficient_evidence"
            if "insufficient_context" in decisions and not verifier_candidates
            else "unsupported_claims"
        )
        return finish(refusal, status=refusal_status)

    safe_answer = " ".join(item["claim"] for item in verified_claims)
    has_partial_content = (
        any(item != "supported" for item in decisions)
        or rejected_claim_count > 0
        or bool(missing_aspects)
    )
    if has_partial_content:
        safe_answer += (
            "\n\nSome parts of your question could not be answered "
            "from the provided documents."
        )

    verified_sources = {}
    for claim in verified_claims:
        source_key = claim["id"]
        if source_key not in verified_sources:
            source_record = next(
                (item for item in sources if item.get("id") == source_key),
                None,
            )
            if source_record is None:
                diagnostics["quote_chunk_rejections"]["verified_source_missing"] = (
                    diagnostics["quote_chunk_rejections"].get("verified_source_missing", 0) + 1
                )
                continue
            verified_sources[source_key] = {
                **source_record,
                "supports_claims": [],
            }
        verified_sources[source_key]["supports_claims"].append(claim["claim"])

    if not verified_sources:
        return finish(refusal, status="unsupported_claims")

    diagnostics["approved_claim_count"] = len(verified_claims)
    return finish(
        safe_answer,
        sources=list(verified_sources.values()),
        status="ok",
    )



# --------------------------------------------------
# 6. DEBUG: Inspect duplicate chunks in ChromaDB
# --------------------------------------------------

def inspect_duplicate_chunks(target_collection=None):

    target_collection = _resolve_collection(target_collection)

    data = target_collection.get(
        include=["documents", "metadatas"]
    )

    seen = {}
    duplicates = []

    for chunk_id, document, metadata in zip(
        data["ids"],
        data["documents"],
        data["metadatas"]
    ):

        key = (
            metadata.get("source_path"),
            metadata.get("chunk_index")
        )

        if key in seen:
            duplicates.append({
                "duplicate_id": chunk_id,
                "original_id": seen[key],
                "source": metadata.get("source"),
                "chunk_index": metadata.get("chunk_index"),
                "text": document
            })
        else:
            seen[key] = chunk_id

    print("\nDuplicate chunk inspection")
    print("--------------------------")
    print("Total stored chunks:", len(data["ids"]))
    print("Duplicate chunks:", len(duplicates))

    for duplicate in duplicates:
        print(duplicate)

    return duplicates


# --------------------------------------------------
# 7. DEBUG: Clean duplicate chunks
# --------------------------------------------------

def cleanup_duplicate_chunks(target_collection=None):

    target_collection = _resolve_collection(target_collection)
    duplicates = inspect_duplicate_chunks(target_collection)

    if not duplicates:
        print("No duplicate chunks found.")
        return

    duplicate_ids = [
        item["duplicate_id"]
        for item in duplicates
    ]

    target_collection.delete(ids=duplicate_ids)

    print("\nDuplicate cleanup completed.")
    print("Removed duplicate records:", len(duplicate_ids))
    print("Remaining stored chunks:", target_collection.count())



# --------------------------------------------------
# 8. DOCUMENT MANAGEMENT
# --------------------------------------------------

def get_indexed_documents(target_collection=None):
    """
    Return all indexed documents stored in ChromaDB.
    """

    target_collection = _resolve_collection(target_collection)
    data = target_collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in data["metadatas"]:

        source_path = metadata.get("source_path")
        source_name = metadata.get("source", "Unknown")

        if not source_path:
            continue

        if source_path not in documents:
            documents[source_path] = {
                "name": source_name,
                "source_path": source_path,
                "chunk_count": 0
            }

        documents[source_path]["chunk_count"] += 1

    return list(documents.values())


def get_document_count(source_path, target_collection=None):
    """
    Return the number of chunks belonging to one document.
    """

    target_collection = _resolve_collection(target_collection)
    result = target_collection.get(
        where={"source_path": source_path},
        include=["metadatas"]
    )

    return len(result["ids"])


def delete_document(source_path, target_collection=None):
    """
    Delete all chunks belonging to one document.
    """

    target_collection = _resolve_collection(target_collection)
    result = target_collection.get(
        where={"source_path": source_path},
        include=["metadatas"]
    )

    document_ids = result["ids"]

    if not document_ids:
        return 0

    target_collection.delete(ids=document_ids)

    print(
        f"Deleted {len(document_ids)} chunks "
        f"from {source_path}"
    )

    return len(document_ids)
