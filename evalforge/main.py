"""
EvalForge — Main Pipeline Orchestrator
Runs the complete evaluation and regression detection pipeline:
  1. Build test suites
  2. Initialize RAG pipeline
  3. Run test suite against pipeline v1 (baseline)
  4. Run test suite against pipeline v2 (candidate)
  5. Evaluate both runs with LLM-as-Judge
  6. Detect regressions between v1 and v2
  7. Print scorecard and regression report
"""
import json
import os
import time
from datetime import datetime

from .config import EvalConfig, EVAL_DIMENSIONS
from .evaluation.metrics import format_scorecard, weighted_overall_score
from .evaluation.scorer import EvalScorer
from .rag.pipeline import RAGPipeline, PIPELINE_V1, PIPELINE_V2
from .rag.test_suites import build_golden_test_suite, build_edge_case_suite
from .regression.detector import RegressionDetector


def run_pipeline(max_cases: int | None = None):
    """Execute the full EvalForge evaluation pipeline."""

    print("=" * 65)
    print("  EvalForge — GenAI Evaluation & Regression Testing")
    print(f"  Run started: {datetime.now().isoformat()}")
    print("=" * 65)

    config = EvalConfig()
    os.makedirs(config.data_path, exist_ok=True)
    os.makedirs(config.results_path, exist_ok=True)

    pipeline_start = time.time()

    # ─────────────────────────────────────────────
    # STEP 1: Build Test Suites
    # ─────────────────────────────────────────────
    print("\n[1/6] Building test suites...")
    golden_suite = build_golden_test_suite()
    edge_suite = build_edge_case_suite()

    # Combine and optionally limit
    all_cases = golden_suite.cases + edge_suite.cases
    if max_cases:
        all_cases = all_cases[:max_cases]

    print(f"  Golden suite: {len(golden_suite.cases)} cases")
    print(f"  Edge cases: {len(edge_suite.cases)} cases")
    print(f"  Running: {len(all_cases)} total cases")

    # ─────────────────────────────────────────────
    # STEP 2: Initialize RAG Pipeline
    # ─────────────────────────────────────────────
    print("\n[2/6] Initializing RAG pipeline...")
    rag = RAGPipeline(config)
    init_stats = rag.initialize()
    print(f"  Indexed {init_stats['documents_indexed']} documents")
    print(f"  Embedding model: {init_stats['embedding_model']}")

    # ─────────────────────────────────────────────
    # STEP 3: Run Pipeline V1 (Baseline)
    # ─────────────────────────────────────────────
    print(f"\n[3/6] Running RAG pipeline: {PIPELINE_V1.name}...")
    v1_responses = rag.run_test_suite(all_cases, PIPELINE_V1)
    print(f"  Completed {len(v1_responses)} queries")
    avg_latency_v1 = sum(r.latency_ms for r in v1_responses) / len(v1_responses)
    print(f"  Avg latency: {avg_latency_v1:.0f}ms")

    # ─────────────────────────────────────────────
    # STEP 4: Run Pipeline V2 (Candidate)
    # ─────────────────────────────────────────────
    print(f"\n[4/6] Running RAG pipeline: {PIPELINE_V2.name}...")
    v2_responses = rag.run_test_suite(all_cases, PIPELINE_V2)
    print(f"  Completed {len(v2_responses)} queries")
    avg_latency_v2 = sum(r.latency_ms for r in v2_responses) / len(v2_responses)
    print(f"  Avg latency: {avg_latency_v2:.0f}ms")

    # ─────────────────────────────────────────────
    # STEP 5: Evaluate Both Runs with LLM-as-Judge
    # ─────────────────────────────────────────────
    print(f"\n[5/6] Evaluating with LLM-as-Judge ({config.num_judges} judges × {len(EVAL_DIMENSIONS)} dimensions)...")

    scorer = EvalScorer(config)

    print(f"\n  --- Evaluating {PIPELINE_V1.name} ---")
    v1_summary = scorer.evaluate_run(
        test_cases=all_cases,
        rag_responses=v1_responses,
        run_id=f"{config.run_id}_v1",
        pipeline_config_name=PIPELINE_V1.name,
    )

    print(f"\n  --- Evaluating {PIPELINE_V2.name} ---")
    v2_summary = scorer.evaluate_run(
        test_cases=all_cases,
        rag_responses=v2_responses,
        run_id=f"{config.run_id}_v2",
        pipeline_config_name=PIPELINE_V2.name,
    )

    # Print scorecards
    print(f"\n  {'='*50}")
    print(f"  SCORECARD: {PIPELINE_V1.name}")
    print(f"  {'='*50}")
    print(f"  {format_scorecard(v1_summary.dimension_averages)}")
    print(f"\n  Category breakdown:")
    for cat, score in sorted(v1_summary.category_breakdown.items()):
        print(f"    {cat:<16} {score:.3f}")

    print(f"\n  {'='*50}")
    print(f"  SCORECARD: {PIPELINE_V2.name}")
    print(f"  {'='*50}")
    print(f"  {format_scorecard(v2_summary.dimension_averages)}")
    print(f"\n  Category breakdown:")
    for cat, score in sorted(v2_summary.category_breakdown.items()):
        print(f"    {cat:<16} {score:.3f}")

    # ─────────────────────────────────────────────
    # STEP 6: Regression Detection
    # ─────────────────────────────────────────────
    print(f"\n[6/6] Running regression detection...")
    detector = RegressionDetector(config)
    regression_report = detector.compare(v1_summary, v2_summary)

    # ─────────────────────────────────────────────
    # PIPELINE SUMMARY
    # ─────────────────────────────────────────────
    elapsed = time.time() - pipeline_start

    print(f"\n{'='*65}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"  Run ID: {config.run_id}")
    print(f"  Total API calls: ~{len(all_cases) * 2 + len(all_cases) * 2 * config.num_judges * len(EVAL_DIMENSIONS)}")
    print(f"{'='*65}")

    summary = {
        "run_id": config.run_id,
        "elapsed_seconds": round(elapsed, 2),
        "test_cases": len(all_cases),
        "v1_overall": round(v1_summary.overall_average, 3),
        "v2_overall": round(v2_summary.overall_average, 3),
        "regression_verdict": regression_report.overall_verdict,
        "v1_dimensions": {k: round(v, 3) for k, v in v1_summary.dimension_averages.items()},
        "v2_dimensions": {k: round(v, 3) for k, v in v2_summary.dimension_averages.items()},
    }

    summary_path = os.path.join(config.data_path, "pipeline_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Results saved to {config.results_path}")
    return summary


if __name__ == "__main__":
    # Run with limited cases for demo (remove max_cases for full run)
    run_pipeline(max_cases=8)
