# EvalForge — GenAI Evaluation & Regression Testing Framework

A production-grade evaluation framework that benchmarks RAG pipelines and LLM agents across quality dimensions, detects regressions across model/prompt versions, and surfaces results through an interactive dashboard.

## Architecture

```
[Test Suites] → [RAG Pipeline] → [LLM-as-Judge Evaluators] → [Score Aggregation]
                                                                      ↓
                                                            [Regression Detector]
                                                                      ↓
                                                          [FastAPI + Dashboard]
```

## Key Features

- **5-Dimension Evaluation**: Faithfulness, answer relevance, context precision, hallucination detection, safety
- **LLM-as-Judge**: Structured rubric-based evaluation with multi-judge consensus and confidence scoring
- **Regression Detection**: Statistical comparison across model/prompt versions with severity classification
- **RAG Pipeline**: Built-in ChromaDB-backed retrieval pipeline as evaluation target
- **Test Suite Management**: Golden datasets, edge cases, adversarial inputs
- **FastAPI Service**: REST API for CI/CD integration
- **Interactive Dashboard**: Streamlit UI for visual regression analysis

## Tech Stack

Python, FastAPI, OpenAI API, ChromaDB, DuckDB, Streamlit

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python -m evalforge.main
```

## Project Structure

```
evalforge/
├── config.py                 # Configuration
├── main.py                   # Orchestrator
├── rag/
│   ├── pipeline.py           # ChromaDB-backed RAG pipeline
│   └── test_suites.py        # Golden datasets and test cases
├── evaluation/
│   ├── judge.py              # LLM-as-Judge engine
│   ├── metrics.py            # 5-dimension scoring
│   └── scorer.py             # Aggregation and consensus
├── regression/
│   └── detector.py           # Regression detection with statistical tests
└── api/
    └── server.py             # FastAPI service
```
