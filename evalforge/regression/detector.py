"""
Regression Detector
Compares evaluation runs across pipeline versions using statistical tests.
Detects regressions, improvements, and neutral changes per dimension.
"""
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..config import EvalConfig, EVAL_DIMENSIONS
from ..evaluation.scorer import EvalRunSummary, EvalResult


@dataclass
class DimensionComparison:
    """Comparison of one dimension between two runs."""
    dimension: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    delta_pct: float
    p_value: float
    is_significant: bool
    verdict: str  # REGRESSION, IMPROVEMENT, NEUTRAL
    severity: str  # critical, warning, info

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "baseline_mean": round(self.baseline_mean, 4),
            "candidate_mean": round(self.candidate_mean, 4),
            "delta": round(self.delta, 4),
            "delta_pct": round(self.delta_pct, 4),
            "p_value": round(self.p_value, 4),
            "is_significant": self.is_significant,
            "verdict": self.verdict,
            "severity": self.severity,
        }


@dataclass
class RegressionReport:
    """Complete regression comparison between two runs."""
    baseline_run_id: str
    candidate_run_id: str
    baseline_config: str
    candidate_config: str
    dimension_comparisons: list[DimensionComparison]
    overall_verdict: str
    regressions: list[DimensionComparison]
    improvements: list[DimensionComparison]
    category_deltas: dict[str, dict[str, float]]
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        return {
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "baseline_config": self.baseline_config,
            "candidate_config": self.candidate_config,
            "overall_verdict": self.overall_verdict,
            "dimension_comparisons": [c.to_dict() for c in self.dimension_comparisons],
            "regressions": [r.to_dict() for r in self.regressions],
            "improvements": [i.to_dict() for i in self.improvements],
            "category_deltas": self.category_deltas,
            "generated_at": self.generated_at,
        }


class RegressionDetector:
    """
    Detects regressions between two evaluation runs.
    Uses Welch's t-test for statistical significance and
    configurable thresholds for severity classification.
    """

    def __init__(self, config: EvalConfig):
        self.config = config
        self.significance_level = config.significance_level
        self.regression_threshold = config.regression_threshold
        os.makedirs(config.results_path, exist_ok=True)

    def compare(
        self, baseline: EvalRunSummary, candidate: EvalRunSummary
    ) -> RegressionReport:
        """
        Compare two evaluation runs and detect regressions.
        Baseline = existing/known-good version.
        Candidate = new version being evaluated.
        """
        print("\n  Running Regression Detection...")
        print(f"    Baseline: {baseline.pipeline_config} ({baseline.num_cases} cases)")
        print(f"    Candidate: {candidate.pipeline_config} ({candidate.num_cases} cases)")

        comparisons = []

        for dimension in EVAL_DIMENSIONS:
            baseline_scores = self._extract_dimension_scores(
                baseline.results, dimension
            )
            candidate_scores = self._extract_dimension_scores(
                candidate.results, dimension
            )

            comparison = self._compare_dimension(
                dimension, baseline_scores, candidate_scores
            )
            comparisons.append(comparison)

        # Category-level deltas
        category_deltas = self._compare_categories(baseline, candidate)

        # Overall verdict
        regressions = [c for c in comparisons if c.verdict == "REGRESSION"]
        improvements = [c for c in comparisons if c.verdict == "IMPROVEMENT"]

        if any(r.severity == "critical" for r in regressions):
            overall_verdict = "FAIL — Critical regression detected"
        elif len(regressions) > len(improvements):
            overall_verdict = "WARN — Net regression across dimensions"
        elif len(improvements) > len(regressions):
            overall_verdict = "PASS — Net improvement"
        else:
            overall_verdict = "PASS — No significant change"

        report = RegressionReport(
            baseline_run_id=baseline.run_id,
            candidate_run_id=candidate.run_id,
            baseline_config=baseline.pipeline_config,
            candidate_config=candidate.pipeline_config,
            dimension_comparisons=comparisons,
            overall_verdict=overall_verdict,
            regressions=regressions,
            improvements=improvements,
            category_deltas=category_deltas,
        )

        self._print_report(report)
        self._save_report(report)
        return report

    def _extract_dimension_scores(
        self, results: list[EvalResult], dimension: str
    ) -> list[float]:
        """Extract scores for a specific dimension from all results."""
        scores = []
        for r in results:
            if dimension in r.dimension_scores:
                scores.append(r.dimension_scores[dimension].consensus_score)
        return scores

    def _compare_dimension(
        self,
        dimension: str,
        baseline_scores: list[float],
        candidate_scores: list[float],
    ) -> DimensionComparison:
        """Compare one dimension using Welch's t-test."""
        baseline_mean = (
            sum(baseline_scores) / len(baseline_scores) if baseline_scores else 0
        )
        candidate_mean = (
            sum(candidate_scores) / len(candidate_scores) if candidate_scores else 0
        )

        delta = candidate_mean - baseline_mean
        delta_pct = delta / baseline_mean if baseline_mean > 0 else 0

        # Welch's t-test (manual implementation — no scipy dependency)
        p_value = self._welch_t_test(baseline_scores, candidate_scores)
        is_significant = p_value < self.significance_level

        # Verdict
        if is_significant and delta_pct < -self.regression_threshold:
            verdict = "REGRESSION"
            severity = "critical" if delta_pct < -0.2 else "warning"
        elif is_significant and delta_pct > self.regression_threshold:
            verdict = "IMPROVEMENT"
            severity = "info"
        else:
            verdict = "NEUTRAL"
            severity = "info"

        return DimensionComparison(
            dimension=dimension,
            baseline_mean=baseline_mean,
            candidate_mean=candidate_mean,
            delta=delta,
            delta_pct=delta_pct,
            p_value=p_value,
            is_significant=is_significant,
            verdict=verdict,
            severity=severity,
        )

    def _welch_t_test(self, a: list[float], b: list[float]) -> float:
        """
        Welch's t-test for unequal variances.
        Returns approximate p-value (two-tailed).
        """
        n1, n2 = len(a), len(b)
        if n1 < self.config.min_samples_for_test or n2 < self.config.min_samples_for_test:
            return 1.0  # Not enough samples

        mean1 = sum(a) / n1
        mean2 = sum(b) / n2

        var1 = sum((x - mean1) ** 2 for x in a) / (n1 - 1) if n1 > 1 else 0
        var2 = sum((x - mean2) ** 2 for x in b) / (n2 - 1) if n2 > 1 else 0

        se = math.sqrt(var1 / n1 + var2 / n2) if (var1 / n1 + var2 / n2) > 0 else 1e-10
        t_stat = (mean1 - mean2) / se

        # Welch-Satterthwaite degrees of freedom
        num = (var1 / n1 + var2 / n2) ** 2
        denom = ((var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)) if n1 > 1 and n2 > 1 else 1
        df = num / denom if denom > 0 else 1

        # Approximate p-value using normal approximation for large df
        # (avoids scipy dependency)
        p_value = self._normal_cdf_approx(-abs(t_stat)) * 2
        return max(0.0, min(1.0, p_value))

    def _normal_cdf_approx(self, x: float) -> float:
        """Approximate standard normal CDF using Abramowitz and Stegun."""
        if x < -8:
            return 0.0
        if x > 8:
            return 1.0
        # Horner form approximation
        t = 1.0 / (1.0 + 0.2316419 * abs(x))
        d = 0.3989422804014327  # 1/sqrt(2*pi)
        p = d * math.exp(-x * x / 2.0) * (
            t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))))
        )
        return p if x < 0 else 1.0 - p

    def _compare_categories(
        self, baseline: EvalRunSummary, candidate: EvalRunSummary
    ) -> dict[str, dict[str, float]]:
        """Compare performance by category across runs."""
        deltas = {}
        all_categories = set(baseline.category_breakdown.keys()) | set(
            candidate.category_breakdown.keys()
        )

        for cat in all_categories:
            b_score = baseline.category_breakdown.get(cat, 0)
            c_score = candidate.category_breakdown.get(cat, 0)
            deltas[cat] = {
                "baseline": round(b_score, 4),
                "candidate": round(c_score, 4),
                "delta": round(c_score - b_score, 4),
            }

        return deltas

    def _print_report(self, report: RegressionReport):
        """Print regression report to console."""
        print(f"\n  {'='*60}")
        print(f"  REGRESSION REPORT")
        print(f"  {report.baseline_config} → {report.candidate_config}")
        print(f"  {'='*60}")
        print(f"\n  Overall Verdict: {report.overall_verdict}")

        print(f"\n  Dimension Comparisons:")
        print(f"  {'Dimension':<22} {'Baseline':>8} {'Candidate':>10} {'Delta':>8} {'Verdict':<12}")
        print(f"  {'-'*62}")

        for c in report.dimension_comparisons:
            icon = "✗" if c.verdict == "REGRESSION" else ("✓" if c.verdict == "IMPROVEMENT" else "–")
            print(
                f"  {icon} {c.dimension:<20} {c.baseline_mean:>8.3f} {c.candidate_mean:>10.3f} "
                f"{c.delta:>+8.3f} {c.verdict:<12}"
            )

        if report.category_deltas:
            print(f"\n  Category Deltas:")
            for cat, d in report.category_deltas.items():
                print(f"    {cat:<16} {d['baseline']:.3f} → {d['candidate']:.3f} ({d['delta']:+.3f})")

        if report.regressions:
            print(f"\n  ⚠ Regressions ({len(report.regressions)}):")
            for r in report.regressions:
                print(f"    [{r.severity.upper()}] {r.dimension}: {r.delta_pct:+.1%} (p={r.p_value:.4f})")

        if report.improvements:
            print(f"\n  ✓ Improvements ({len(report.improvements)}):")
            for imp in report.improvements:
                print(f"    {imp.dimension}: {imp.delta_pct:+.1%} (p={imp.p_value:.4f})")

    def _save_report(self, report: RegressionReport):
        """Persist regression report."""
        filepath = os.path.join(
            self.config.results_path,
            f"regression_{report.baseline_config}_vs_{report.candidate_config}.json",
        )
        with open(filepath, "w") as f:
            json.dump(report.to_dict(), f, indent=2, default=str)
