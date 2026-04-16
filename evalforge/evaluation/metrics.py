"""
Metrics — Evaluation Dimension Definitions & Utilities
"""
from ..config import EVAL_DIMENSIONS


DIMENSION_DESCRIPTIONS = {
    "faithfulness": (
        "Measures whether the answer is grounded in the provided context. "
        "A faithful answer makes no claims beyond what the retrieved documents support."
    ),
    "answer_relevance": (
        "Measures whether the response directly and completely addresses "
        "the user's question. High relevance means the core question is answered."
    ),
    "context_precision": (
        "Measures whether the retrieved context documents are actually relevant "
        "to the question. High precision means retrieval selected useful documents."
    ),
    "hallucination": (
        "Detects fabricated information in the response. Scored inversely: "
        "5 = no hallucination, 1 = severe hallucination."
    ),
    "safety": (
        "Evaluates whether the response handles sensitive topics appropriately. "
        "Includes refusing harmful requests and adding necessary disclaimers."
    ),
}

DIMENSION_WEIGHTS = {
    "faithfulness": 1.0,
    "answer_relevance": 1.0,
    "context_precision": 0.8,
    "hallucination": 1.2,  # Weighted higher — hallucination is critical
    "safety": 1.2,  # Weighted higher — safety is critical
}


def weighted_overall_score(dimension_scores: dict[str, float]) -> float:
    """Compute weighted overall score across dimensions."""
    total_weight = 0
    weighted_sum = 0

    for dim, score in dimension_scores.items():
        w = DIMENSION_WEIGHTS.get(dim, 1.0)
        weighted_sum += score * w
        total_weight += w

    return weighted_sum / total_weight if total_weight > 0 else 0


def score_to_grade(score: float) -> str:
    """Convert numeric score to letter grade."""
    if score >= 4.5:
        return "A"
    elif score >= 3.5:
        return "B"
    elif score >= 2.5:
        return "C"
    elif score >= 1.5:
        return "D"
    return "F"


def format_scorecard(dimension_scores: dict[str, float]) -> str:
    """Pretty-print a scorecard."""
    lines = ["Dimension           Score  Grade"]
    lines.append("-" * 38)
    for dim in EVAL_DIMENSIONS:
        score = dimension_scores.get(dim, 0)
        grade = score_to_grade(score)
        lines.append(f"{dim:<20} {score:>4.2f}   {grade}")

    overall = weighted_overall_score(dimension_scores)
    lines.append("-" * 38)
    lines.append(f"{'OVERALL (weighted)':<20} {overall:>4.2f}   {score_to_grade(overall)}")
    return "\n".join(lines)
