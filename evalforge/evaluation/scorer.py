"""
Scorer — Aggregation & Consensus
Aggregates multi-judge evaluations into consensus scores with confidence weighting.
"""
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..config import EVAL_DIMENSIONS, EvalConfig
from .judge import JudgmentResult, LLMJudge
from ..rag.pipeline import RAGResponse
from ..rag.test_suites import TestCase


@dataclass
class DimensionScore:
    """Aggregated score for one dimension across multiple judges."""
    dimension: str
    consensus_score: float
    raw_scores: list[int]
    confidence: float
    agreement_rate: float  # How much judges agreed
    reasoning_summary: str

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "consensus_score": round(self.consensus_score, 3),
            "raw_scores": self.raw_scores,
            "confidence": round(self.confidence, 3),
            "agreement_rate": round(self.agreement_rate, 3),
            "reasoning_summary": self.reasoning_summary,
        }


@dataclass
class EvalResult:
    """Complete evaluation result for one test case."""
    test_case_id: str
    query: str
    answer: str
    expected_answer: str
    category: str
    domain: str
    pipeline_config: str
    dimension_scores: dict[str, DimensionScore]
    overall_score: float
    overall_confidence: float
    latency_ms: float
    token_usage: dict
    evaluated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        return {
            "test_case_id": self.test_case_id,
            "query": self.query,
            "answer": self.answer[:200],
            "expected_answer": self.expected_answer[:200],
            "category": self.category,
            "domain": self.domain,
            "pipeline_config": self.pipeline_config,
            "dimension_scores": {
                k: v.to_dict() for k, v in self.dimension_scores.items()
            },
            "overall_score": round(self.overall_score, 3),
            "overall_confidence": round(self.overall_confidence, 3),
            "latency_ms": round(self.latency_ms, 2),
            "token_usage": self.token_usage,
            "evaluated_at": self.evaluated_at,
        }


@dataclass
class EvalRunSummary:
    """Summary of a complete evaluation run."""
    run_id: str
    pipeline_config: str
    num_cases: int
    results: list[EvalResult]
    dimension_averages: dict[str, float]
    overall_average: float
    category_breakdown: dict[str, float]
    domain_breakdown: dict[str, float]
    total_latency_ms: float
    total_tokens: int

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "pipeline_config": self.pipeline_config,
            "num_cases": self.num_cases,
            "dimension_averages": {
                k: round(v, 3) for k, v in self.dimension_averages.items()
            },
            "overall_average": round(self.overall_average, 3),
            "category_breakdown": {
                k: round(v, 3) for k, v in self.category_breakdown.items()
            },
            "domain_breakdown": {
                k: round(v, 3) for k, v in self.domain_breakdown.items()
            },
            "total_latency_ms": round(self.total_latency_ms, 2),
            "total_tokens": self.total_tokens,
        }


class EvalScorer:
    """
    Orchestrates evaluation: runs RAG pipeline, sends to judges,
    aggregates consensus scores, and produces run summaries.
    """

    def __init__(self, config: EvalConfig):
        self.config = config
        self.judge = LLMJudge(config)
        self.results_path = config.results_path
        os.makedirs(self.results_path, exist_ok=True)

    def aggregate_judgments(
        self, judgments: list[JudgmentResult]
    ) -> DimensionScore:
        """
        Aggregate multiple judge evaluations into a consensus score.
        Uses confidence-weighted averaging with agreement detection.
        """
        scores = [j.score for j in judgments]
        confidences = [j.confidence for j in judgments]
        reasonings = [j.reasoning for j in judgments]

        # Confidence-weighted average
        total_weight = sum(confidences) if sum(confidences) > 0 else 1.0
        weighted_score = sum(s * c for s, c in zip(scores, confidences)) / total_weight

        # Agreement rate: fraction of judges that agree with the mode
        score_counts = Counter(scores)
        mode_count = score_counts.most_common(1)[0][1]
        agreement_rate = mode_count / len(scores)

        # Overall confidence: average confidence * agreement rate
        avg_confidence = sum(confidences) / len(confidences)
        overall_confidence = avg_confidence * agreement_rate

        # Summarize reasoning from the highest-confidence judge
        best_judge_idx = confidences.index(max(confidences))
        reasoning_summary = reasonings[best_judge_idx]

        return DimensionScore(
            dimension=judgments[0].dimension,
            consensus_score=weighted_score,
            raw_scores=scores,
            confidence=overall_confidence,
            agreement_rate=agreement_rate,
            reasoning_summary=reasoning_summary,
        )

    def evaluate_single_case(
        self,
        test_case: TestCase,
        rag_response: RAGResponse,
    ) -> EvalResult:
        """Evaluate a single test case response across all dimensions."""
        # Get multi-judge evaluations for all dimensions
        all_judgments = self.judge.evaluate_all_dimensions(
            query=test_case.query,
            answer=rag_response.answer,
            contexts=rag_response.retrieved_contexts,
            expected=test_case.expected_answer,
        )

        # Aggregate per dimension
        dimension_scores = {}
        for dimension, judgments in all_judgments.items():
            dimension_scores[dimension] = self.aggregate_judgments(judgments)

        # Overall score: average across dimensions
        dim_values = [ds.consensus_score for ds in dimension_scores.values()]
        overall_score = sum(dim_values) / len(dim_values) if dim_values else 0

        # Overall confidence
        conf_values = [ds.confidence for ds in dimension_scores.values()]
        overall_confidence = sum(conf_values) / len(conf_values) if conf_values else 0

        return EvalResult(
            test_case_id=test_case.id,
            query=test_case.query,
            answer=rag_response.answer,
            expected_answer=test_case.expected_answer,
            category=test_case.category,
            domain=test_case.domain,
            pipeline_config=rag_response.pipeline_config,
            dimension_scores=dimension_scores,
            overall_score=overall_score,
            overall_confidence=overall_confidence,
            latency_ms=rag_response.latency_ms,
            token_usage=rag_response.token_usage,
        )

    def evaluate_run(
        self,
        test_cases: list[TestCase],
        rag_responses: list[RAGResponse],
        run_id: str,
        pipeline_config_name: str,
    ) -> EvalRunSummary:
        """Run full evaluation across all test cases and aggregate."""
        results = []

        for i, (case, response) in enumerate(zip(test_cases, rag_responses)):
            print(f"    Evaluating [{i+1}/{len(test_cases)}] {case.id}...")
            result = self.evaluate_single_case(case, response)
            results.append(result)

        # Compute dimension averages
        dimension_averages = {}
        for dim in EVAL_DIMENSIONS:
            scores = [
                r.dimension_scores[dim].consensus_score
                for r in results
                if dim in r.dimension_scores
            ]
            dimension_averages[dim] = sum(scores) / len(scores) if scores else 0

        # Category breakdown
        category_breakdown = self._breakdown_by_field(results, "category")
        domain_breakdown = self._breakdown_by_field(results, "domain")

        # Totals
        total_latency = sum(r.latency_ms for r in results)
        total_tokens = sum(r.token_usage.get("total_tokens", 0) for r in results)
        overall_avg = sum(r.overall_score for r in results) / len(results) if results else 0

        summary = EvalRunSummary(
            run_id=run_id,
            pipeline_config=pipeline_config_name,
            num_cases=len(results),
            results=results,
            dimension_averages=dimension_averages,
            overall_average=overall_avg,
            category_breakdown=category_breakdown,
            domain_breakdown=domain_breakdown,
            total_latency_ms=total_latency,
            total_tokens=total_tokens,
        )

        # Save results
        self._save_run(summary)
        return summary

    def _breakdown_by_field(
        self, results: list[EvalResult], field_name: str
    ) -> dict[str, float]:
        """Average overall score grouped by a field (category or domain)."""
        groups: dict[str, list[float]] = {}
        for r in results:
            key = getattr(r, field_name, "unknown")
            if key not in groups:
                groups[key] = []
            groups[key].append(r.overall_score)

        return {k: sum(v) / len(v) for k, v in groups.items()}

    def _save_run(self, summary: EvalRunSummary):
        """Persist evaluation run results."""
        filepath = os.path.join(
            self.results_path,
            f"eval_run_{summary.run_id}_{summary.pipeline_config}.json",
        )
        data = summary.to_dict()
        data["results"] = [r.to_dict() for r in summary.results]

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)
