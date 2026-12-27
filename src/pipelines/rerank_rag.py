"""Pipeline 2 — RAG + Re-ranking: lấy rộng TOP_K_RETRIEVE ứng viên bằng vector search, cross-encoder chấm lại,
giữ TOP_K_FINAL chunk tốt nhất rồi mới đưa cho LLM."""
import time

from src import config
from src.pipelines.base import Pipeline


class RerankRAG(Pipeline):
    key = "rerank"
    method = config.METHODS["rerank"]

    def __init__(self, vectorstore, reranker, llm=None, candidates: int | None = None, top_k: int | None = None):
        super().__init__(llm)
        self.vectorstore = vectorstore
        self.reranker = reranker
        self.candidates = candidates or config.TOP_K_RETRIEVE
        self.top_k = top_k or config.TOP_K_FINAL

    def retrieve(self, question: str) -> dict:
        start = time.perf_counter()
        hits = self.vectorstore.search(question, k=self.candidates)
        vector_time = time.perf_counter() - start

        start = time.perf_counter()
        scores = self.reranker.score(question, [chunk.text for chunk, _ in hits])
        # Hoà điểm thì giữ thứ tự vector search (sorted ổn định)
        order = sorted(range(len(hits)), key=lambda i: -scores[i])[:self.top_k]
        reranker_name = getattr(self.reranker, "name", None)
        reranker_backend = "lexical" if reranker_name == "lexical" else "cross-encoder"
        return {"chunks": [hits[i][0] for i in order],
                "rerank_scores": [round(scores[i], 4) for i in order],
                # Vị trí ban đầu (tính từ 1) của mỗi chunk trong kết quả vector search — để thấy re-ranking đổi gì
                "initial_ranks": [i + 1 for i in order],
                "candidates": len(hits),
                "reranker_model": reranker_name,
                "reranker_backend": reranker_backend,
                "timings": {"vector": vector_time, "rerank": time.perf_counter() - start}}
