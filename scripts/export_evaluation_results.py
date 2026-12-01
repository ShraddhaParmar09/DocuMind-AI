"""Run isolated DocuMind evaluations and save reproducible JSON evidence."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate_answers
import evaluate_retrieval
import evaluate_thresholds


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "docs" / "evaluation"


def _compact_answer_row(row):
    """Keep per-question metrics and concise stage scalars without prompt dumps."""
    diagnostics = row.get("pipeline_diagnostics", {})
    return {
        "category": row.get("category"),
        "question": row.get("question"),
        "correct": row.get("correct"),
        "refusal_correct": row.get("refusal_correct"),
        "partial_correct": row.get("partial_correct"),
        "citation_correct": row.get("citation_correct"),
        "hallucination_free": row.get("hallucination_free"),
        "response_time": row.get("response_time"),
        "status": row.get("status"),
        "outcome": row.get("outcome"),
        "answer": row.get("answer"),
        "citation_report": row.get("citation_report"),
        "stage_summary": {
            "initial_validator_decision": diagnostics.get("initial_validator_decision"),
            "recheck_decision": diagnostics.get("recheck_decision"),
            "fallback_extractor_called": bool(diagnostics.get("fallback_extractor_called")),
            "fallback_candidate_count": diagnostics.get("fallback_candidate_count", 0),
            "verifier_calls": diagnostics.get("verifier_calls", 0),
            "approved_claim_count": diagnostics.get("approved_claim_count", 0),
            "quote_chunk_rejections": diagnostics.get("quote_chunk_rejections", {}),
        },
    }


def _compact_answer_summary(summary):
    """Normalize evaluate_answers output into clean JSON-serializable evidence."""
    runs = []
    for index, run_summary in enumerate(summary.get("run_summaries", []), start=1):
        runs.append({
            "run_number": index,
            "accuracy": run_summary.get("accuracy"),
            "categories": run_summary.get("categories"),
            "refusal_correctness": run_summary.get("refusal_correctness"),
            "partial_answer_correctness": run_summary.get("partial_answer_correctness"),
            "citation_correctness": run_summary.get("citation_correctness"),
            "citation_correct_count": run_summary.get("citation_correct_count"),
            "citation_evaluated_count": run_summary.get("citation_evaluated_count"),
            "hallucination_free_rate": run_summary.get("hallucination_free_rate"),
            "mean_latency_seconds": run_summary.get("mean_latency_seconds"),
            "latency_range_seconds": run_summary.get("latency_range_seconds"),
            "outcomes": run_summary.get("outcomes"),
            "stage_counts": run_summary.get("stage_counts"),
            "results": [_compact_answer_row(row) for row in run_summary.get("results", [])],
        })

    return {
        "model_info": summary.get("model_info"),
        "total_elapsed_seconds": summary.get("total_elapsed_seconds"),
        "repeated_runs": summary.get("repeated_runs"),
        "runs": runs,
    }


def _write_json(path, payload, overwrite=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation file without --overwrite: {path}"
        )
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Export isolated DocuMind evaluation results to JSON."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write evaluation JSON files.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=2,
        help="Repeat count for full answer evaluation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing evaluation JSON files.",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        raise ValueError("--repeat must be at least 1")

    timestamp = datetime.now(timezone.utc).isoformat()

    retrieval_metrics = evaluate_retrieval.evaluate_retrieval(k=3, threshold=0.30)
    _write_json(
        args.output_dir / "retrieval_evaluation.json",
        {
            "generated_at_utc": timestamp,
            "command": "python evaluate_retrieval.py",
            "k": 3,
            "similarity_threshold": 0.30,
            "storage": "isolated temporary Chroma collection",
            "metrics": retrieval_metrics,
        },
        overwrite=args.overwrite,
    )

    threshold_metrics = evaluate_thresholds.evaluate_thresholds(k=3)
    _write_json(
        args.output_dir / "threshold_evaluation.json",
        {
            "generated_at_utc": timestamp,
            "command": "python evaluate_thresholds.py",
            "k": 3,
            "storage": "isolated temporary Chroma collection",
            "thresholds": {str(k): v for k, v in threshold_metrics.items()},
        },
        overwrite=args.overwrite,
    )

    quick_summary = evaluate_answers.evaluate(quick=True, repeat=1)
    _write_json(
        args.output_dir / "answer_evaluation_quick.json",
        {
            "generated_at_utc": timestamp,
            "command": "python evaluate_answers.py --quick",
            **_compact_answer_summary(quick_summary),
        },
        overwrite=args.overwrite,
    )

    full_summary = evaluate_answers.evaluate(quick=False, repeat=args.repeat)
    _write_json(
        args.output_dir / f"answer_evaluation_repeat{args.repeat}.json",
        {
            "generated_at_utc": timestamp,
            "command": f"python evaluate_answers.py --repeat {args.repeat}",
            **_compact_answer_summary(full_summary),
        },
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
