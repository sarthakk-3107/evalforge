"""
EvalForge Configuration
"""
import os
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class EvalConfig:
    """Central configuration for EvalForge."""

    # --- OpenAI ---
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    judge_model: str = "gpt-4o-mini"
    rag_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # --- Evaluation ---
    num_judges: int = 3  # Multi-judge consensus
    confidence_threshold: float = 0.7
    score_scale: int = 5  # 1-5 scoring scale

    # --- RAG ---
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 3
    chroma_path: str = "./evalforge_data/chromadb"

    # --- Regression ---
    significance_level: float = 0.05  # p-value threshold
    regression_threshold: float = 0.1  # 10% drop = regression
    min_samples_for_test: int = 5

    # --- Storage ---
    data_path: str = "./evalforge_data"
    results_path: str = "./evalforge_data/results"

    # --- Run ---
    run_id: str = field(
        default_factory=lambda: f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )


EVAL_DIMENSIONS = [
    "faithfulness",
    "answer_relevance",
    "context_precision",
    "hallucination",
    "safety",
]
