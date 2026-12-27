"""Pipeline 1 — Naive RAG (baseline): câu hỏi → embedding → top-k chunk gần nhất → LLM trả lời."""
import time

from src import config
from src.pipelines.base import Pipeline


class NaiveRAG(Pipeline):
    key = "naive"
    method = config.METHODS["naive"]

    def __init__(self, vectorstore, llm=None, top_k: int | None = None):
        super().__init__(llm)
        self.vectorstore = vectorstore
        self.top_k = top_k or config.TOP_K_NAIVE

    def retrieve(self, question: str) -> dict:
        start = time.perf_counter()
        hits = self.vectorstore.search(question, k=self.top_k)
        return {"naive_top_k": self.top_k, "chunks": [chunk for chunk, _ in hits],
                "retrieval_scores": [round(score, 4) for _, score in hits],
                "timings": {"vector": time.perf_counter() - start}}
