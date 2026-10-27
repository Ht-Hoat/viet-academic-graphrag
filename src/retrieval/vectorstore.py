"""Vector index dùng chung cho cả 3 pipeline: lưu vector của mọi chunk, tìm top-k chunk gần câu hỏi nhất.

Vector đã chuẩn hoá độ dài 1 nên tích vô hướng = cosine similarity. Có FAISS (faiss-cpu) thì dùng
IndexFlatIP (tìm chính xác, rất nhanh); chưa cài thì tự tính bằng numpy — kết quả như nhau.

Lưu ra đĩa: vectors.npy + chunks.jsonl + meta.json (ghi tên model embedding để không nạp nhầm index).
"""
import json
from pathlib import Path

import numpy as np

from src import config
from src.data.chunker import Chunk, chunk_to_dict, to_chunk
from src.retrieval.embeddings import embedding_name


def _unit_rows(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype="float32")
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-9, None)


class VectorStore:
    def __init__(self, embedder, chunks: list[Chunk], vectors):
        self.embedder = embedder
        self.chunks = [to_chunk(c) for c in chunks]
        self.vectors = _unit_rows(vectors) if len(self.chunks) else np.zeros((0, 1), dtype="float32")
        if len(self.vectors) != len(self.chunks):
            raise ValueError("Số vector không khớp số chunk")
        self._faiss = None
        try:
            import faiss

            if len(self.chunks):
                self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
                self._faiss.add(self.vectors)
        except ImportError:
            pass

    def __len__(self):
        return len(self.chunks)

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    @classmethod
    def build(cls, chunks: list, embedder, batch_size: int = 256, progress: bool = True) -> "VectorStore":
        chunks = [to_chunk(c) for c in chunks]
        batches = range(0, len(chunks), batch_size)
        if progress:
            from tqdm import tqdm

            batches = tqdm(batches, desc="Tạo embedding", unit="lô")
        vectors = []
        for start in batches:
            vectors.extend(embedder.embed_documents([c.text for c in chunks[start:start + batch_size]]))
        return cls(embedder, chunks, vectors)

    def search(self, query: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        """Top-k chunk gần câu hỏi nhất, kèm điểm cosine."""
        k = min(k or config.TOP_K_FINAL, len(self.chunks))
        if k <= 0:
            return []
        query_vector = _unit_rows(self.embedder.embed_query(query))
        if self._faiss is not None:
            scores, indices = self._faiss.search(query_vector, k)
            pairs = zip(indices[0], scores[0])
        else:
            scores = self.vectors @ query_vector[0]
            top = np.argsort(-scores, kind="stable")[:k]
            pairs = zip(top, scores[top])
        return [(self.chunks[int(i)], float(s)) for i, s in pairs if i >= 0]

    def similarity_search(self, query: str, k: int | None = None) -> list[Chunk]:
        return [chunk for chunk, _ in self.search(query, k)]

    # ===== Lưu / nạp =====
    def save(self, directory=None) -> Path:
        directory = Path(directory or config.INDEX_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk_to_dict(chunk), ensure_ascii=False) + "\n")
        meta = {"embedding_model": embedding_name(self.embedder), "chunks": len(self.chunks),
                "dim": int(self.vectors.shape[1]) if len(self.chunks) else 0}
        (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return directory

    @classmethod
    def load(cls, embedder, directory=None) -> "VectorStore":
        directory = Path(directory or config.INDEX_DIR)
        if not (directory / "meta.json").exists():
            raise FileNotFoundError(f"Chưa có vector index ở {directory} — chạy `python -m src.cli index` trước")
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta["embedding_model"] != embedding_name(embedder):
            raise ValueError(f"Index được tạo bằng '{meta['embedding_model']}' nhưng đang dùng "
                             f"'{embedding_name(embedder)}' — chạy lại `python -m src.cli index`")
        lines = (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        chunks = [to_chunk(json.loads(line)) for line in lines if line.strip()]
        return cls(embedder, chunks, np.load(directory / "vectors.npy"))
