# DocuMind AI

DocuMind AI is a local, privacy-preserving Retrieval-Augmented Generation (RAG) application for question answering over uploaded `.txt` and `.pdf` documents. It pairs local semantic retrieval in ChromaDB with multi-stage evidence validation in Ollama so returned answers include only claims backed by exact retrieved quotes and verified against their source chunks.

## v1.0 Scope

- **Document Ingestion**: Upload `.txt` (UTF-8 / UTF-8-SIG) and `.pdf` files (`pypdf` per-page extraction with `[PAGE_NUMBER: N]` markers) and reject files with no readable text.
- **Paragraph-Aware Chunking**: Split text by page and paragraph (`chunk_size=1000`, `overlap=150`) with oversized-block character splitting and deterministic SHA-256 chunk IDs.
- **Embeddings & Vector Storage**: Local `sentence-transformers/all-MiniLM-L6-v2` embeddings persisted in ChromaDB (`./chroma_db`, collection `document_chunks_multi`, cosine space).
- **Semantic Retrieval & Source Diversity**: Cosine similarity filtering (`similarity_threshold=0.30` in app and evaluations) followed by round-robin source diversity across documents and similarity re-ranking (`k=3` in app and evaluations).
- **Multi-Document Question Answering & Citations**: Expandable source cards showing filename, PDF page number or chunk index, similarity score, retrieved text, and the specific verified claims supported by each chunk.
- **Evidence-Based Claim Validation**: Multi-stage pipeline (generation -> initial validator -> optional partial recheck -> fallback evidence extraction -> deterministic unique quote/chunk matching -> independent claim-to-evidence verifier).
- **Safe Partial Answers, Refusals & Error Handling**: Fail-closed behavior on missing evidence, unverified claims, malformed JSON/verifier responses, or Ollama connection/timeout errors.
- **Document Management & Chat UI**: Streamlit interface (`app.py`) with sidebar document listing, chunk counts, per-document deletion, collision-safe upload IDs, and status-aware chat history.
- **Automated Tests & Isolated Evaluations**: Mocked unit/regression tests and real-Ollama evaluation scripts using disposable temporary Chroma directories.

## Architecture & Data Flow

```mermaid
flowchart TD
    A["Upload TXT / PDF (app.py)"] --> B["Extract Text & Page Markers"]
    B --> C{"Readable text?"}
    C -- No --> C1["Warn & Skip"]
    C -- Yes --> D["Chunking (1000 chars, 150 overlap) & SHA-256 IDs"]
    D --> E["ChromaDB + all-MiniLM-L6-v2 (./chroma_db)"]

    Q["User Question"] --> R["retrieve_chunks (threshold >= 0.30, source diversity, top k)"]
    E --> R
    R --> R0{"Any valid chunks?"}
    R0 -- No --> REF["Refusal (insufficient_evidence)"]
    R0 -- Yes --> G["Ollama qwen2.5:3b: Draft Answer"]
    G --> V["Initial Validator (JSON claims + quotes)"]
    V --> RC{"Needs recheck?"}
    RC -- Yes --> REC["Partial Recheck"]
    RC -- No --> FB{"Recovery needed?"}
    REC --> FB
    FB -- Yes --> EXT["Fallback Evidence Extractor"]
    FB -- No --> QM["Deterministic Quote & Unique Chunk Matcher"]
    EXT --> QM
    QM --> VER["Independent Claim Verifier (qwen2.5:3b)"]
    VER --> OUT{"Verified claims?"}
    OUT -- Yes --> ANS["Verified Answer + Missing-Part Caveat + Citations"]
    OUT -- No --> REF2["Fail-Closed Refusal / Error Status"]
```

### How Citations and Evidence Validation Work

1. **Draft Generation**: `answer_question` retrieves up to `k` chunks passing `similarity_threshold`, labels them `E1`, `E2`, ..., and prompts `qwen2.5:3b` to answer using only the supplied context.
2. **Claim & Quote Extraction**:
   - The **initial validator** breaks the answer into individual verbatim claims, each paired with one `evidence_id` and an exact contiguous `evidence_quote`.
   - If the validator returns `unsupported`, or returns `partial`/`insufficient_context` with invalid quotes, **partial recheck** re-examines the generated answer.
   - Whenever recovery is needed (`partial`, `insufficient_context`, `unsupported`, or refusal/missing-information text), the **fallback evidence extractor** inspects all labeled retrieved chunks to recover any supported subparts omitted earlier—even if another claim already mapped.
3. **Deterministic Quote & Chunk Resolution** (`_resolve_claim_evidence`):
   - Normalizes whitespace and case (preserving punctuation and Unicode).
   - Rejects quotes that are missing, appear more than once across chunks (`ambiguous_quote`), or cite the wrong `evidence_id` (`evidence_id_mismatch`).
   - Rejects placeholder claims and deduplicates repeated claims before verification.
4. **Independent Claim Verification**:
   - Every surviving candidate is sent to an independent `qwen2.5:3b` verifier call that checks whether the specific chunk text directly entails the claim.
   - Malformed or inconsistent verifier responses fail closed with `invalid_model_response`.
   - Only verifier-approved claims are joined into the final answer and attached to `sources` via `supports_claims`. If any part was missing, unsupported, or rejected, a fixed caveat is appended.

## Technologies Used

- **UI**: Streamlit (`1.66.1`)
- **Vector Store**: ChromaDB (`1.5.9`)
- **Embeddings**: Sentence Transformers (`5.3.0`, `sentence-transformers/all-MiniLM-L6-v2`)
- **Local LLM Runtime**: Ollama (`0.6.3`, `qwen2.5:3b`)
- **PDF Parsing**: pypdf (`6.21.4`)

## Installation & Setup

1. Create and activate a Python virtual environment (Python 3.12 recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Install [Ollama](https://ollama.com/) and pull the model used by the pipeline:

```powershell
ollama pull qwen2.5:3b
```

4. Ensure the Ollama service is running before querying documents in the app or running answer evaluations.

## Running the Application

```powershell
streamlit run app.py
```

1. In the sidebar under **Add documents**, upload one or more `.txt` or `.pdf` files and click **Index documents**.
2. Inspect indexed files and chunk counts under **Indexed documents**, or delete individual documents as needed.
3. Ask questions in the chat input. Expand **Sources** below an answer to view the cited PDF page or chunk index, similarity score, retrieved text, and supported claims.

The Streamlit app uses the persistent `./chroma_db` directory and collection `document_chunks_multi`.

## Running Tests

Run the full automated unit and regression test suite with:

```powershell
python -m unittest discover -v
```

Test modules:

- `test_chunking.py` — paragraph chunking, overlap, oversized blocks, and parameter validation.
- `test_document_management.py` — PDF page metadata, document listing/counting/deletion, and upload filename collision IDs.
- `test_retrieval_improvement.py` — similarity threshold filtering and round-robin source diversity.
- `test_evaluation_metrics.py` — citation matching, retrieval metrics, repeated-run aggregation, temporary collection cleanup, and embeddings fixture sufficiency.
- `test_phase2_regressions.py` — empty-file guards, Ollama/JSON error handling, quote matching, independent verifier enforcement, and chat history status rendering.
- `test_phase3_regressions.py` — multi-subpart fallback recovery when one claim already maps, duplicate/bad-ID/ambiguous/malformed fallback handling, opt-in stage diagnostics, prompt rules, and neutral fallback schema behavior.

All tests use in-memory collection doubles, mocks, or temporary files; running them does not open or modify `./chroma_db`.

## Running Evaluations

These scripts evaluate real embeddings and/or real local Ollama (`qwen2.5:3b`) responses using fixed fixtures from `evaluation_utils.py` inside isolated temporary Chroma directories that are deleted on exit (never touching `./chroma_db`):

```powershell
python evaluate_answers.py --quick
python evaluate_answers.py
python evaluate_answers.py --repeat 2
python evaluate_retrieval.py
python evaluate_thresholds.py
python evaluate.py
```

- `evaluate_answers.py --quick`: runs 4 representative cases (`answerable`, `unanswerable`, `partial`, and `hallucination`).
- `evaluate_answers.py` (optional `--repeat N`): runs the full 12-case dataset (`4 answerable`, `4 unanswerable`, `4 partial`) with a 60-second per-request Ollama timeout and reports per-category accuracy, citation correctness, refusal rate, latency, and run-to-run outcome changes.
- `evaluate_retrieval.py` & `evaluate_thresholds.py`: report Precision@K, Recall@K, and MRR across retrieval configurations.
- `evaluate.py`: runs both full answer evaluation and retrieval evaluation.

## Known Limitations

- **Small Local Model Conservatism & Latency**: `qwen2.5:3b` can conservatively refuse mixed/partial questions instead of isolating the answerable subpart, and multi-stage CPU inference takes several seconds per question (cold model loads can exceed the 60s evaluation timeout).
- **Strict Substring Quote Matching**: Valid paraphrases are rejected if the validator fails to copy an exact contiguous substring from a single chunk, or if identical text appears in multiple retrieved chunks (`ambiguous_quote`).
- **Semantic-Only Retrieval**: v1.0 relies solely on dense cosine similarity (`all-MiniLM-L6-v2`) without lexical/keyword matching.
- **Text-Based PDFs Only**: `pypdf` extracts embedded text; scanned image PDFs without a text layer produce no readable content.
- **Small Evaluation Corpus**: Built-in evaluation metrics reflect a small fixed fixture set (`rag_notes.txt` and `python_notes.txt`) rather than large-scale domain benchmarks.

## Future Plans (v2.0)

- Hybrid retrieval (combining dense embeddings with BM25 lexical search) and cross-encoder reranking.
- Configurable LLM/embedding model selection and streaming responses in the UI.
- OCR support for scanned PDFs and broader document format support.
- Expanded multi-document and multi-hop evaluation benchmarks.

## Database-Writing & Legacy Utilities

The scripts below interact with persistent `./chroma_db` collections or are early learning scripts; do **not** run them as tests:

- `app.py` — indexes uploaded files and deletes selected documents in `document_chunks_multi`.
- `check_documents.py` — indexes fixture files into the default persistent collection.
- `chroma_rag.py` — upserts into the persistent `document_chunks` collection.
- `rag_chat.py` — deletes and recreates `document_chunks` before indexing.
- `rag_pipeline_backup.py` — legacy backup whose `answer_question` deletes and recreates `document_chunks`.
- `main.py` — early keyword-chunking learning script (`data/sample_notes.txt`).
- `chroma_test.py`, `embedding_test.py`, `similarity_test.py`, `ollama_test.py`, `inspect_chunks.py`, `inspect_eval_chunks.py`, `semantic_search.py` — manual experiment/inspection scripts.
