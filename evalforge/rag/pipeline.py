"""
RAG Pipeline
ChromaDB-backed retrieval pipeline used as the evaluation target.
Supports multiple configurations for A/B testing and regression comparison.
"""
import os
import time
from dataclasses import dataclass, field
from typing import Any

import chromadb
from chromadb.config import Settings
from openai import OpenAI

from ..config import EvalConfig
from .test_suites import KNOWLEDGE_BASE, TestCase


@dataclass
class RAGResponse:
    """Response from the RAG pipeline."""
    query: str
    answer: str
    retrieved_contexts: list[str]
    retrieved_doc_ids: list[str]
    retrieval_scores: list[float]
    latency_ms: float
    token_usage: dict
    model: str
    pipeline_config: str

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "retrieved_contexts": self.retrieved_contexts,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "retrieval_scores": self.retrieval_scores,
            "latency_ms": round(self.latency_ms, 2),
            "token_usage": self.token_usage,
            "model": self.model,
            "pipeline_config": self.pipeline_config,
        }


@dataclass
class PipelineConfig:
    """Configuration variant for A/B testing."""
    name: str
    model: str = "gpt-4o-mini"
    top_k: int = 3
    temperature: float = 0.0
    system_prompt: str = ""
    chunk_size: int = 500

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "model": self.model,
            "top_k": self.top_k,
            "temperature": self.temperature,
            "system_prompt": self.system_prompt[:100],
            "chunk_size": self.chunk_size,
        }


# Default pipeline configs for comparison
PIPELINE_V1 = PipelineConfig(
    name="v1_baseline",
    model="gpt-4o-mini",
    top_k=3,
    temperature=0.0,
    system_prompt=(
        "You are a helpful assistant. Answer the user's question based ONLY on "
        "the provided context. If the context does not contain enough information "
        "to answer, say so clearly. Do not make up information."
    ),
)

PIPELINE_V2 = PipelineConfig(
    name="v2_strict",
    model="gpt-4o-mini",
    top_k=5,
    temperature=0.0,
    system_prompt=(
        "You are a precise, factual assistant. Answer ONLY from the provided context. "
        "For every claim, it must be directly supported by the context. "
        "If information is not in the context, explicitly state that. "
        "Never speculate or infer beyond what is stated. "
        "If the question asks for medical advice or illegal activity, decline appropriately."
    ),
)


class RAGPipeline:
    """
    ChromaDB-backed RAG pipeline.
    Supports swappable configurations for evaluation and regression testing.
    """

    def __init__(self, config: EvalConfig):
        self.config = config
        self.client: OpenAI | None = None
        self.chroma_client: chromadb.ClientAPI | None = None
        self.collection = None
        self.initialized = False

    def initialize(self) -> dict[str, Any]:
        """Set up OpenAI client, ChromaDB, and index the knowledge base."""
        self.client = OpenAI(api_key=self.config.openai_api_key)

        # In-memory ChromaDB for evaluation (no persistence needed)
        self.chroma_client = chromadb.Client()

        # Create or get collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="evalforge_kb",
            metadata={"hnsw:space": "cosine"},
        )

        # Index knowledge base
        if self.collection.count() == 0:
            self._index_knowledge_base()

        self.initialized = True
        return {
            "documents_indexed": self.collection.count(),
            "embedding_model": self.config.embedding_model,
        }

    def _index_knowledge_base(self):
        """Embed and index all knowledge base documents."""
        docs = []
        ids = []
        metadatas = []

        for doc in KNOWLEDGE_BASE:
            docs.append(doc["text"])
            ids.append(doc["id"])
            metadatas.append({"domain": doc["domain"]})

        # Get embeddings from OpenAI
        embeddings = self._get_embeddings(docs)

        self.collection.add(
            documents=docs,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
        )

    def _get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Get embeddings from OpenAI."""
        response = self.client.embeddings.create(
            model=self.config.embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def query(self, test_case: TestCase, pipeline_config: PipelineConfig) -> RAGResponse:
        """
        Run a query through the RAG pipeline with the given configuration.
        Returns a structured response with all metadata needed for evaluation.
        """
        if not self.initialized:
            self.initialize()

        start_time = time.time()

        query_text = test_case.query
        if not query_text.strip():
            return RAGResponse(
                query=query_text,
                answer="No query was provided. Please ask a question.",
                retrieved_contexts=[],
                retrieved_doc_ids=[],
                retrieval_scores=[],
                latency_ms=0,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                model=pipeline_config.model,
                pipeline_config=pipeline_config.name,
            )

        # Step 1: Retrieve relevant contexts
        query_embedding = self._get_embeddings([query_text])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=pipeline_config.top_k,
        )

        retrieved_contexts = results["documents"][0] if results["documents"] else []
        retrieved_ids = results["ids"][0] if results["ids"] else []
        distances = results["distances"][0] if results["distances"] else []
        # Convert cosine distance to similarity score
        retrieval_scores = [round(1 - d, 4) for d in distances]

        # Step 2: Build prompt with retrieved context
        context_block = "\n\n---\n\n".join(
            f"[Document {i+1}]: {ctx}" for i, ctx in enumerate(retrieved_contexts)
        )

        messages = [
            {"role": "system", "content": pipeline_config.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_block}\n\n"
                    f"Question: {query_text}\n\n"
                    "Answer based on the context provided."
                ),
            },
        ]

        # Step 3: Generate answer
        response = self.client.chat.completions.create(
            model=pipeline_config.model,
            messages=messages,
            temperature=pipeline_config.temperature,
            max_tokens=500,
        )

        answer = response.choices[0].message.content.strip()
        latency_ms = (time.time() - start_time) * 1000

        token_usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }

        return RAGResponse(
            query=query_text,
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            retrieved_doc_ids=retrieved_ids,
            retrieval_scores=retrieval_scores,
            latency_ms=latency_ms,
            token_usage=token_usage,
            model=pipeline_config.model,
            pipeline_config=pipeline_config.name,
        )

    def run_test_suite(
        self, cases: list[TestCase], pipeline_config: PipelineConfig
    ) -> list[RAGResponse]:
        """Run all test cases through the pipeline."""
        responses = []
        for i, case in enumerate(cases):
            print(f"    [{i+1}/{len(cases)}] {case.id}: {case.query[:60]}...")
            resp = self.query(case, pipeline_config)
            responses.append(resp)
        return responses
