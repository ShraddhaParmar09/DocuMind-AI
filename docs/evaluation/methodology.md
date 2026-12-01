# Evaluation Methodology & Reproducibility

All DocuMind AI evaluations run in **isolated temporary ChromaDB directories** (`evaluation_utils.temporary_evaluation_collection`) using fixed, synthetic in-code documents (`evaluation_utils.EVALUATION_DOCUMENTS`). The persistent `./chroma_db` database and user documents in `./data` are never opened, modified, or queried during evaluation.

## Saved Evaluation Artifacts

| File | Command | Scope |
| :--- | :--- | :--- |
| `retrieval_evaluation.json` | `python evaluate_retrieval.py` | 4 retrieval queries at `k=3`, `similarity_threshold=0.30` |
| `threshold_evaluation.json` | `python evaluate_thresholds.py` | 4 retrieval queries across thresholds `0.20`, `0.30`, `0.40`, `0.50` |
| `answer_evaluation_quick.json` | `python evaluate_answers.py --quick` | 4 representative cases (`answerable`, `unanswerable`, `partial`, `hallucination`) |
| `answer_evaluation_repeat2.json` | `python evaluate_answers.py --repeat 2` | Full 12-case dataset repeated across 2 independent runs (`n=24` executions) |

To regenerate all JSON artifacts and PNG charts from scratch against temporary ChromaDB collections:

```powershell
python scripts/export_evaluation_results.py --overwrite
python scripts/generate_evaluation_charts.py
```

To regenerate only the charts from the saved JSON files:

```powershell
python scripts/generate_evaluation_charts.py
```

## Metric Definitions & Distinctions

- **Unit & Regression Tests (`python -m unittest discover -v`)**: Deterministic tests using mocks and in-memory collection doubles. They verify chunking, upload collision IDs, quote matching, verifier fail-closed behavior, diagnostics, and recovery logic—they do **not** measure real LLM or embedding accuracy.
- **Retrieval Performance (`Precision@3`, `Recall@3`, `MRR`)**: Measured directly against ChromaDB + `sentence-transformers/all-MiniLM-L6-v2` without calling Ollama. Checks whether relevant `(source, chunk_index)` pairs are retrieved in the top `k=3` chunks.
- **Answerable Accuracy**: Fraction of answerable questions where `status == "ok"`, the pipeline does not refuse, all `expected_groups` appear in the answer, and no `must_not_contain` phrase appears.
- **Unanswerable Refusal Correctness**: Fraction of unanswerable questions where the pipeline refuses (`status in ("insufficient_evidence", "unsupported_claims")` or refusal text) and does not emit any `must_not_contain` phrase.
- **Partial-Answer Performance**: Fraction of mixed questions (containing one answerable subpart and one unanswerable subpart) where `status == "ok"`, the answer does not refuse outright, all `expected_groups` for the supported subpart are present, the missing-information signal (`"could not be answered from the provided documents"`) is present, and no forbidden hallucinated phrase appears.
- **Citation Correctness**: Evaluated only on cases with `expected_sources` (`answerable` and `partial` cases; excludes `unanswerable`). Marked correct only when a returned source matches an expected `(source, chunk_index)` **and** its `supports_claims` list contains all `expected_groups`.
- **Latency & Repeated-Run Consistency**: Wall-clock seconds per question execution (including retrieval + multi-stage Ollama calls; `<0.05s` rows indicate threshold-filtered early refusals with zero LLM calls) and outcome transitions between adjacent runs on the fixed 12-case dataset.
