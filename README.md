<div align="center">

# DocuMind AI

**Ask your documents. Get evidence-backed answers.**

An evidence-grounded Retrieval-Augmented Generation (RAG) application built with Python, Streamlit, ChromaDB, sentence-transformers, and Ollama.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.66.1-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5.9-6366F1?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A3b-0B1020?style=flat-square)

[Overview](#overview) • [Demo](#demo) • [Features](#features) • [Architecture](#architecture) • [Evaluation](#evaluation) • [Getting Started](#getting-started) • [Known Limitations](#known-limitations)

<br />

<img src="docs/assets/screenshots/05-evidence-citations.png" alt="DocuMind AI answering a question with expanded source citations and supported claims" width="90%" />

</div>

---

## Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [Features](#features)
- [Architecture](#architecture)
- [Evaluation](#evaluation)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Testing & Evaluation](#testing--evaluation)
- [Project Structure](#project-structure)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [License](#license)

---

## Overview

DocuMind AI is a local document question-answering application designed around **fail-closed evidence verification**. Instead of trusting a language model's raw response, every answer passes through deterministic quote-to-chunk matching and an independent entailment verifier before reaching the user.

### Why It Exists

Standard RAG prototypes often leak unsupported claims when retrieved context only partially covers a question or when a small local LLM fills gaps from pretrained memory. DocuMind AI addresses this by separating **draft generation** from **evidence extraction**, **unique chunk resolution**, and **independent claim verification**:

- **Grounded output only**: Sentences that cannot be traced to an exact, unambiguous quotation inside one specific retrieved chunk are dropped before display.
- **Explicit uncertainty**: Unanswerable questions return a clear refusal, and partially answerable questions surface only verified claims paired with a fixed missing-information notice.
- **Inspectable citations**: Every supported claim is linked directly to its source filename, PDF page or chunk index, cosine similarity score, and retrieved chunk text.

---

## Demo

End-to-end local workflow captured from the running Streamlit interface using synthetic demonstration documents in an isolated temporary ChromaDB directory:

<div align="center">
  <img src="docs/assets/screenshots/documind-demo.gif" alt="DocuMind AI workflow: upload documents, ask a question, inspect citations, and safely refuse unanswerable queries" width="85%" />
</div>

### Application Screenshots

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/01-app-overview.png" alt="DocuMind AI landing view" />
      <p align="center"><sub><b>1. Application Overview</b> — Clean Streamlit chat workspace and sidebar controls.</sub></p>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/02-document-upload.png" alt="Uploading synthetic TXT documents" />
      <p align="center"><sub><b>2. Document Upload</b> — Multi-file TXT and PDF upload in the sidebar.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/03-document-library.png" alt="Indexed document library with chunk counts" />
      <p align="center"><sub><b>3. Indexed Document Library</b> — Indexing confirmations, per-file chunk counts, and total stored chunks.</sub></p>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/04-question-answering.png" alt="Question answering with verified response" />
      <p align="center"><sub><b>4. Question Answering</b> — Verified claims assembled from retrieved context with source cards.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/05-evidence-citations.png" alt="Expanded source citation card" />
      <p align="center"><sub><b>5. Source Citations</b> — Expanded chunk view showing similarity score, retrieved text, and <code>supports_claims</code>.</sub></p>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/06-safe-refusal.png" alt="Safe refusal on an unanswerable question" />
      <p align="center"><sub><b>6. Safe Refusal</b> — Out-of-scope questions fail closed with a clear status banner and zero hallucinated facts.</sub></p>
    </td>
  </tr>
</table>

---

## Features

All capabilities listed below are implemented and verified in DocuMind AI v1.0:

- **PDF and TXT Upload**: Accepts `.txt` (UTF-8 / UTF-8-SIG) and `.pdf` uploads (`pypdf`), rejects empty or unreadable files via `has_readable_content`, and disambiguates filename collisions with SHA-256 content hashes (`choose_upload_source_id`).
- **Page-Aware Chunking**: Preserves `[PAGE_NUMBER: N]` boundaries for PDFs and splits paragraphs with `chunk_size=1000` and `overlap=150` (falling back to bounded character splitting on unbroken blocks).
- **Local Embeddings & Vector Storage**: Embeds chunks with `sentence-transformers/all-MiniLM-L6-v2` and stores them in persistent ChromaDB (`./chroma_db`, cosine space, collection `document_chunks_multi`), cleaning up stale chunks on re-index.
- **Similarity Filtering & Source Diversity**: `retrieve_chunks` filters candidates by `similarity >= similarity_threshold` (`0.30` in app and evaluations), applies round-robin source diversity across indexed files, and restores similarity ranking for the top `k` (`3`) chunks.
- **Local LLM Generation & Multi-Stage Validation**: Uses `ollama.chat` (`qwen2.5:3b`) for draft generation, initial claim validation, conditional partial recheck, and fallback evidence extraction to recover supported subparts even when an earlier stage already mapped one claim.
- **Deterministic Quote & Evidence-ID Checks**: `_resolve_claim_evidence` enforces non-empty claim/quote/ID fields, whitespace/case-normalized exact substring matching inside **exactly one** retrieved chunk, matching `evidence_id`, placeholder rejection, and claim deduplication.
- **Independent Evidence Verifier**: Sends every surviving candidate to a separate `qwen2.5:3b` entailment check and fails closed (`invalid_model_response`) on malformed or inconsistent verifier JSON.
- **Safe Partial Answers & Refusals**: Constructs responses strictly from verifier-approved claims, appends a fixed missing-information notice whenever parts are unverified or missing, and renders status-aware UI alerts (`ok`, `insufficient_evidence`, `unsupported_claims`, `ollama_unavailable`, `invalid_model_response`, `ollama_error`).
- **Document Management & Chat History**: Lists indexed documents with chunk counts, supports per-document deletion (`delete_document`), and persists message status and citations in Streamlit session state.
- **Automated Tests & Reproducible Evaluations**: Includes 69 unit/regression tests and isolated temporary-ChromaDB evaluation scripts with exportable JSON reports and reproducible PNG charts.

---

## Architecture

```mermaid
flowchart TD
    U["Sidebar Upload (.txt / .pdf)"] --> E["extract_text + Page Markers"]
    E --> G{"has_readable_content?"}
    G -- "No" --> W["Warn & Skip"]
    G -- "Yes" --> C["index_document: Page & Paragraph Chunking (1000 / 150)"]
    C --> DB["ChromaDB + all-MiniLM-L6-v2"]

    Q["User Question (app.py)"] --> R["retrieve_chunks (threshold >= 0.30, source diversity, top k=3)"]
    DB --> R
    R --> R0{"Valid chunks retrieved?"}
    R0 -- "No" --> REF["Refusal (insufficient_evidence)"]
    R0 -- "Yes" --> GEN["Ollama qwen2.5:3b: Draft Answer"]
    GEN --> VAL["Initial Validator (JSON claims, evidence_id, quote)"]
    VAL --> RC{"Needs recheck?"}
    RC -- "Yes" --> REC["Partial Recheck (re-examine draft)"]
    RC -- "No" --> FB{"Recovery needed?"}
    REC --> FB
    FB -- "Yes" --> EXT["Fallback Evidence Extractor (all labeled chunks)"]
    FB -- "No" --> QM["Deterministic Quote & Unique Chunk Matcher (_resolve_claim_evidence)"]
    EXT --> QM
    QM --> VER["Independent Claim Verifier (qwen2.5:3b JSON checks)"]
    VER --> OUT{"Approved claims > 0?"}
    OUT -- "Yes" --> ANS["Verified Claims + Missing-Part Caveat + Source Citations"]
    OUT -- "No" --> FAIL["Fail-Closed Refusal or Error Status"]
```

### How Grounding & Verification Work

1. **Labeled Context**: Retrieved chunks are labeled `E1`, `E2`, ... with source name, chunk index, and optional PDF page number.
2. **Untrusted Extraction**: Initial validation, conditional recheck, and fallback extraction propose structured `(claim, evidence_id, evidence_quote)` candidates. Fallback extraction runs whenever `recovery_needed` is true so a second supported subpart can still be recovered even if an earlier claim already mapped.
3. **Deterministic Resolution**: `_resolve_claim_evidence` rejects missing quotes, paraphrased quotes (`quote_not_found`), quotes matching multiple chunks (`ambiguous_quote`), and mismatched chunk IDs (`evidence_id_mismatch`). Surviving claims are deduplicated before verification.
4. **Independent Verification**: A separate verifier call evaluates whether each candidate's specific chunk text directly entails the claim. Only verifier-approved claims appear in the final answer and `sources[*].supports_claims`.

---

## Evaluation

All quantitative metrics below were measured on **2026-12-01** against isolated temporary ChromaDB collections (`evaluation_utils.EVALUATION_DOCUMENTS`) using `qwen2.5:3b` and `all-MiniLM-L6-v2`. Raw JSON outputs and methodology are stored in [docs/evaluation/](docs/evaluation/methodology.md).

> **Note on test vs. evaluation metrics**: The 69 unit and regression tests verify deterministic pipeline logic with mocks and in-memory doubles; they do not measure LLM accuracy. Real model behavior is measured solely by the isolated evaluation scripts below.

### Latest Verified Summary (`2026-12-01`)

| Evaluation Suite | Command | Key Result |
| :--- | :--- | :--- |
| **Full Answer Eval (2 runs, n=24)** | `python evaluate_answers.py --repeat 2` | **17/24 (70.8%)** overall \| **0** timeouts or model errors |
| Answerable | `evaluate_answers.py --repeat 2` | **8/8 (100.0%)** |
| Unanswerable (Refusal) | `evaluate_answers.py --repeat 2` | **8/8 (100.0%)** |
| Partial-Answer | `evaluate_answers.py --repeat 2` | **1/8 (12.5%)** |
| Citation Correctness | `evaluate_answers.py --repeat 2` | **9/16 (56.2%)** expected-citation cases (`8/8` answerable, `1/8` partial) |
| Latency & Run-to-Run Stability | `evaluate_answers.py --repeat 2` | Mean **7.10s** (`0.01–16.68s`) \| **1/12 (8.3%)** outcome transitions |
| **Quick Answer Eval (n=4)** | `python evaluate_answers.py --quick` | **3/4 (75.0%)** (`1/1` answerable, `1/1` unanswerable, `1/1` hallucination, `0/1` partial) |
| **Semantic Retrieval (k=3, 0.30)** | `python evaluate_retrieval.py` | Precision@3 **1.000** \| Recall@3 **1.000** \| MRR **1.000** |
| **Threshold Sweep (k=3)** | `python evaluate_thresholds.py` | Optimal plateau at **0.30** & **0.40** (`1.000 / 1.000 / 1.000`) |

### Evaluation Charts

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/evaluation/01_category_performance.png" alt="Answer evaluation performance by category with numerators and denominators" />
    </td>
    <td width="50%">
      <img src="docs/assets/evaluation/02_citation_correctness.png" alt="Citation correctness across expected-citation cases" />
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/evaluation/03_retrieval_metrics.png" alt="Retrieval Precision@3, Recall@3, and MRR" />
    </td>
    <td width="50%">
      <img src="docs/assets/evaluation/04_threshold_comparison.png" alt="Similarity threshold comparison from 0.20 to 0.50" />
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/evaluation/05_latency_distribution.png" alt="Per-question evaluation latency across two runs" />
    </td>
    <td width="50%">
      <img src="docs/assets/evaluation/06_repeated_run_consistency.png" alt="Repeated-run outcome consistency matrix" />
    </td>
  </tr>
</table>

See [docs/evaluation/methodology.md](docs/evaluation/methodology.md) for metric definitions, dataset scope, and chart regeneration instructions.

---

## Tech Stack

| Layer | Technology | Version / Model |
| :--- | :--- | :--- |
| **Web UI** | Streamlit | `1.66.1` |
| **Vector Database** | ChromaDB | `1.5.9` (`hnsw:space=cosine`) |
| **Embeddings** | Sentence Transformers | `5.3.0` (`sentence-transformers/all-MiniLM-L6-v2`) |
| **Local LLM** | Ollama | `0.6.3` (`qwen2.5:3b`) |
| **PDF Extraction** | pypdf | `6.21.4` |
| **Evaluation Charts** | Pillow | `13.0.0` (bundled via Streamlit) |

---

## Getting Started

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com/) installed and running locally

### Installation (Windows PowerShell)

```powershell
git clone https://github.com/ShraddhaParmar09/DocuMind-AI.git
cd DocuMind-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
ollama pull qwen2.5:3b
```

---

## Usage

Start the Streamlit application:

```powershell
streamlit run app.py
```

1. **Upload & Index**: Use **Add documents** in the sidebar to upload `.txt` or `.pdf` files, then click **Index documents**.
2. **Manage Library**: View indexed files and chunk counts under **Indexed documents**, or expand an entry to delete it from the collection.
3. **Ask Questions**: Enter a question in the chat bar. Verified answers render with expandable **Sources** showing filename, PDF page or chunk index, similarity score, chunk text, and `supports_claims`.
4. **Optional Isolated Demo Store**: Set `DOCUMIND_CHROMA_PATH` before launching Streamlit to point the app at a separate directory without modifying `./chroma_db`:

```powershell
$env:DOCUMIND_CHROMA_PATH = "$env:TEMP\documind-demo-db"
streamlit run app.py
```

---

## Testing & Evaluation

### Automated Unit & Regression Tests

```powershell
python -m unittest discover -v
```

Runs 69 tests across `test_chunking.py`, `test_document_management.py`, `test_retrieval_improvement.py`, `test_evaluation_metrics.py`, `test_phase2_regressions.py`, and `test_phase3_regressions.py` using mocks and in-memory doubles without opening `./chroma_db`.

### Isolated Real-Model Evaluations

```powershell
python evaluate_answers.py --quick
python evaluate_answers.py --repeat 2
python evaluate_retrieval.py
python evaluate_thresholds.py
python evaluate.py
```

### Reproducing Evaluation JSON & Charts

```powershell
python scripts/export_evaluation_results.py --overwrite
python scripts/generate_evaluation_charts.py
```

---

## Project Structure

```text
DocuMind-AI/
├── app.py                              # Streamlit UI, upload, chat history, citations
├── rag_pipeline.py                     # Chunking, indexing, retrieval, validation & verifier
├── evaluation_utils.py                 # Isolated temporary Chroma fixtures & metric helpers
├── evaluate_answers.py                 # Answer, refusal, partial & citation evaluation CLI
├── evaluate_retrieval.py               # Retrieval Precision@K, Recall@K, MRR CLI
├── evaluate_thresholds.py              # Similarity threshold comparison CLI
├── evaluate.py                         # Combined answer + retrieval evaluation runner
├── scripts/
│   ├── export_evaluation_results.py    # Exports isolated evaluation runs to JSON
│   └── generate_evaluation_charts.py   # Renders PNG charts from saved evaluation JSON
├── docs/
│   ├── evaluation/                     # Saved JSON artifacts & methodology.md
│   └── assets/
│       ├── evaluation/                 # Generated evaluation PNG charts
│       └── screenshots/                # Real Streamlit UI screenshots & workflow GIF
├── test_*.py                           # Unit and Phase 2 / Phase 3 regression tests
├── rag_test_support.py                 # In-memory collection test double
└── requirements.txt                    # Pinned Python dependencies
```

---

## Known Limitations

- **Conservative Partial-Answer Behavior**: On mixed questions containing both an answerable subpart and an unanswerable subpart, `qwen2.5:3b` frequently returns `insufficient_context` during generation/validation/fallback rather than isolating the supported half (**1/8 (12.5%)** in the 2-run evaluation). This fails safely without hallucinating, but reduces partial-answer recall.
- **Citation Correctness Tied to Answered Cases**: Because expected-citation cases include both `answerable` and `partial` questions, overall citation correctness is **9/16 (56.2%)** (`8/8` on answerable cases vs. `1/8` on partial cases where the model refused).
- **CPU Inference Latency**: Multi-stage local inference with `qwen2.5:3b` averaged **7.10s** per question across 24 warm runs (up to `16.68s`), and cold model loads on CPU can approach or exceed the 60s evaluation timeout.
- **Strict Substring Quote Matching**: `_resolve_claim_evidence` requires an exact whitespace/case-normalized substring inside a single unique chunk. Valid paraphrases or quotes duplicated identically across chunks (`ambiguous_quote`) are rejected.
- **Dense-Only Retrieval**: v1.0 uses cosine similarity over `all-MiniLM-L6-v2` embeddings without lexical/BM25 keyword matching.
- **Text-Layer-Only PDF Extraction**: `pypdf` extracts embedded text only; scanned image PDFs without a text layer yield no readable content.
- **Small Evaluation Corpus**: Evaluation scripts measure behavior on two fixed synthetic documents (`rag_notes.txt`, `python_notes.txt`) rather than large domain benchmarks.

---

## Roadmap

### v1.0 (Completed)

- [x] PDF and TXT ingestion with empty-file guards and collision-safe upload IDs
- [x] Page-aware paragraph chunking (`1000 / 150`) and ChromaDB storage
- [x] Similarity-filtered semantic retrieval with round-robin source diversity
- [x] Multi-stage claim validation, partial fallback recovery, deterministic quote/ID checks, and independent verifier
- [x] Status-aware Streamlit chat UI with expandable citations and document deletion
- [x] Isolated evaluation suite, reproducible JSON/charts, and 69 unit/regression tests

### v2.0 (Planned — Not Implemented)

- [ ] Hybrid BM25 + dense vector retrieval
- [ ] Cross-encoder reranking for retrieved chunks
- [ ] Conversational multi-turn retrieval
- [ ] Multi-document comparison workflows
- [ ] Improved PDF table and layout extraction
- [ ] DOCX and Markdown ingestion support

---

## License

No `LICENSE` file is currently included in this repository. All rights remain with the repository author unless an explicit license is added.
