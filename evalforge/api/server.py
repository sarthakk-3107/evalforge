"""
FastAPI Service
REST API for running evaluations, fetching results, and CI/CD integration.
"""
import json
import os
from typing import Any

from ..config import EvalConfig, EVAL_DIMENSIONS
from ..evaluation.metrics import format_scorecard, weighted_overall_score


def create_app(config: EvalConfig | None = None):
    """Create and configure the FastAPI application."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    if config is None:
        config = EvalConfig()

    app = FastAPI(
        title="EvalForge API",
        description="GenAI Evaluation & Regression Testing Framework",
        version="1.0.0",
    )

    # --- Request/Response Models ---

    class EvalRequest(BaseModel):
        query: str
        pipeline_config: str = "v1_baseline"

    class RunSuiteRequest(BaseModel):
        suite: str = "golden"
        pipeline_config: str = "v1_baseline"

    class RegressionRequest(BaseModel):
        baseline_config: str = "v1_baseline"
        candidate_config: str = "v2_strict"

    # --- Endpoints ---

    @app.get("/health")
    async def health():
        return {"status": "healthy", "service": "evalforge"}

    @app.get("/dimensions")
    async def list_dimensions():
        """List all evaluation dimensions with descriptions."""
        from ..evaluation.metrics import DIMENSION_DESCRIPTIONS, DIMENSION_WEIGHTS
        return {
            "dimensions": [
                {
                    "name": dim,
                    "description": DIMENSION_DESCRIPTIONS.get(dim, ""),
                    "weight": DIMENSION_WEIGHTS.get(dim, 1.0),
                }
                for dim in EVAL_DIMENSIONS
            ]
        }

    @app.get("/suites")
    async def list_suites():
        """List available test suites."""
        from ..rag.test_suites import build_golden_test_suite, build_edge_case_suite
        golden = build_golden_test_suite()
        edge = build_edge_case_suite()
        return {
            "suites": [golden.to_dict(), edge.to_dict()],
        }

    @app.get("/results")
    async def list_results():
        """List all evaluation run results."""
        results_dir = config.results_path
        if not os.path.exists(results_dir):
            return {"results": []}

        files = [f for f in os.listdir(results_dir) if f.endswith(".json")]
        results = []
        for f in sorted(files):
            filepath = os.path.join(results_dir, f)
            with open(filepath) as fh:
                data = json.load(fh)
                results.append({
                    "filename": f,
                    "run_id": data.get("run_id", ""),
                    "pipeline_config": data.get("pipeline_config", ""),
                    "overall_average": data.get("overall_average", 0),
                    "num_cases": data.get("num_cases", 0),
                })
        return {"results": results}

    @app.get("/results/{filename}")
    async def get_result(filename: str):
        """Get detailed results for a specific run."""
        filepath = os.path.join(config.results_path, filename)
        if not os.path.exists(filepath):
            raise HTTPException(status_code=404, detail="Result not found")
        with open(filepath) as f:
            return json.load(f)

    @app.get("/configs")
    async def list_configs():
        """List available pipeline configurations."""
        from ..rag.pipeline import PIPELINE_V1, PIPELINE_V2
        return {
            "configs": [
                PIPELINE_V1.to_dict(),
                PIPELINE_V2.to_dict(),
            ]
        }

    return app


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the FastAPI server."""
    import uvicorn
    config = EvalConfig()
    app = create_app(config)
    uvicorn.run(app, host=host, port=port)
