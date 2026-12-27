"""Thí nghiệm: đồ thị có CHỌN ứng viên cho reranker tốt hơn vector không, khi số ứng viên bằng nhau?

Đoạn từ đồ thị THAY một phần đoạn từ vector, để mọi bản có đúng EXPERIMENT_POOL (30) ứng viên và dùng chung câu hỏi,
reranker, LLM:

  rerank30       30 đoạn vector                                   → 5 đoạn tốt nhất
  graph30        20 đoạn vector + tối đa 10 đoạn đồ thị (thiếu thì bù bằng vector) → 5 đoạn tốt nhất
  graph30_facts  như graph30 nhưng đoạn thứ 5 nhường chỗ cho các đường quan hệ tốt nhất, tổng độ dài không tăng

Thêm một bản cộng dồn để so với RAG + Re-ranking (top-50): đồ thị có mang về thứ top-50 còn thiếu không?

  graph60        50 đoạn vector + tối đa 10 đoạn đồ thị chưa có trong đó → 5 đoạn tốt nhất

Không định tuyến Global: các bản chỉ khác nhau ở khâu chọn ngữ cảnh.
"""
import time

from src import config
from src.pipelines.base import Pipeline
from src.pipelines.graph_rag import path_to_text


class CachedReranker:
    """Nhớ điểm từng cặp (câu hỏi, đoạn) để các bản so sánh không phải chấm lại cùng một cặp. Điểm không đổi."""

    def __init__(self, reranker):
        self.reranker = reranker
        self.cache = {}

    def score(self, query: str, texts: list[str]) -> list[float]:
        missing = list(dict.fromkeys(t for t in texts if (query, t) not in self.cache))
        for text, value in zip(missing, self.reranker.score(query, missing) if missing else []):
            self.cache[(query, text)] = value
        return [self.cache[(query, text)] for text in texts]


class PoolRerankRAG(Pipeline):
    def __init__(self, key: str, vectorstore, reranker, llm=None, graph=None):
        super().__init__(llm)
        self.key = key
        self.method = config.EXPERIMENTS[key]
        self.vectorstore = vectorstore
        self.reranker = reranker
        self.graph = graph
        self.use_facts = key == "graph30_facts"

    def pool(self, question: str) -> dict:
        """Ứng viên trước khi re-rank (không cần reranker) — cũng dùng để đo bằng chứng trong tập ứng viên."""
        extra = config.EXPERIMENT_GRAPH_CHUNKS
        size = config.TOP_K_RETRIEVE + extra if self.key == "graph60" else config.EXPERIMENT_POOL
        hits = [chunk for chunk, _ in self.vectorstore.search(question, k=config.TOP_K_RETRIEVE if self.key == "graph60" else size)]
        if self.graph is None:
            return {"chunks": hits, "graph_ids": [], "paths": [], "seeds": []}
        kept = hits[:size - extra]
        ids, texts = {c.id for c in kept}, {c.text for c in kept}
        analysis = self.graph.analyze(question)
        seeds, paths = self.graph.find_paths(question, analysis["entities"])
        added = []
        # Lấy dư vì nhiều đoạn từ đồ thị đã có sẵn trong phần vector
        for chunk in self.graph._graph_chunks(paths, [s["key"] for s in seeds], limit=size) if seeds else []:
            if len(added) == extra:
                break
            if chunk.id not in ids and chunk.text not in texts:
                ids.add(chunk.id)
                texts.add(chunk.text)
                added.append(chunk)
        fill = [c for c in hits[len(kept):] if c.id not in ids and c.text not in texts][:size - len(kept) - len(added)]
        return {"chunks": kept + added + fill, "analysis_fallback": analysis["analysis_fallback"],
                 "graph_ids": [c.id for c in added], "paths": paths, "seeds": seeds}

    def _best(self, question: str, items: list, texts: list[str]) -> list:
        scores = self.reranker.score(question, texts)
        return [items[i] for i in sorted(range(len(items)), key=lambda i: -scores[i])]

    def retrieve(self, question: str) -> dict:
        start = time.perf_counter()
        pool = self.pool(question)
        pool_time = time.perf_counter() - start

        start = time.perf_counter()
        candidates = pool["chunks"]
        chunks = self._best(question, candidates, [c.text for c in candidates])[:config.TOP_K_FINAL]
        facts = []
        if self.use_facts and pool["paths"] and len(chunks) == config.TOP_K_FINAL:
            texts = list(dict.fromkeys(path_to_text(path) for path in pool["paths"]))
            budget = len(chunks[-1].text)
            for fact in self._best(question, texts, texts):
                if len(fact) <= budget:
                    facts.append(fact)
                    budget -= len(fact)
            if facts:
                chunks = chunks[:-1]
        used = {c.id for c in chunks}
        extra = {"analysis_fallback": pool["analysis_fallback"]} if self.graph is not None else {}
        return {**extra, "chunks": chunks, "facts": facts, "facts_last": True, "candidates": len(candidates),
                "graph_candidates": len(pool["graph_ids"]),
                "graph_chunks_used": sum(cid in used for cid in pool["graph_ids"]),
                "seed_entities": [s["name"] for s in pool["seeds"]], "graph_paths": facts,
                "timings": {"pool": pool_time, "rerank": time.perf_counter() - start}}
