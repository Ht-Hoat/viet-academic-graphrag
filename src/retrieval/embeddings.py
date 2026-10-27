"""Embedding: biến văn bản thành vector để tìm theo nghĩa. Chạy trên máy, không tốn quota API.

- SentenceTransformerEmbeddings: model thật (mặc định BAAI/bge-m3 — đa ngữ, hỗ trợ tiếng Việt tốt).
  Lần đầu chạy sẽ tải model về (~2 GB).
- HashEmbeddings: vector giả lập bằng cách băm từ — CHỈ để chạy test và chạy thử nhanh, không dùng cho thực nghiệm.

Cả hai đều theo giao diện Embeddings của LangChain (embed_documents / embed_query) nên dùng được với RAGAS.
"""
import hashlib

import numpy as np
from langchain_core.embeddings import Embeddings

from src import config
from src.text import words


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str | None = None, device: str | None = None, batch_size: int | None = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.device = device or config.EMBEDDING_DEVICE
        self.batch_size = batch_size or config.EMBEDDING_BATCH_SIZE
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Cần sentence-transformers: pip install sentence-transformers") from exc
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _prefix(self, kind: str) -> str:
        # Họ model e5 yêu cầu tiền tố "query: " / "passage: "; bge-m3 thì không cần
        return f"{kind}: " if "e5" in self.model_name.lower() else ""

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                    show_progress_bar=len(texts) > self.batch_size)
        return np.asarray(vectors, dtype="float32").tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode([self._prefix("passage") + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self._prefix("query") + text])[0]


class HashEmbeddings(Embeddings):
    """Băm từ đơn + cặp từ liền nhau vào vector cố định. Tất định (dùng md5, không dùng hash() của Python vốn
    đổi theo mỗi lần chạy) nên kết quả test ổn định."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.model_name = f"hash-{dim}"

    def _vector(self, text: str) -> list[float]:
        tokens = words(text)
        features = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        vector = np.zeros(self.dim, dtype="float32")
        for feature in features:
            digest = int(hashlib.md5(feature.encode("utf-8")).hexdigest(), 16)
            vector[digest % self.dim] += 1.0 if (digest >> 64) % 2 else -1.0
        norm = np.linalg.norm(vector)
        return (vector / norm if norm else vector).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def get_embeddings(backend: str | None = None, model: str | None = None) -> Embeddings:
    backend = (backend or config.EMBEDDING_BACKEND).lower()
    if backend == "hash":
        return HashEmbeddings()
    if backend in ("sentence-transformers", "st"):
        return SentenceTransformerEmbeddings(model)
    raise ValueError(f"EMBEDDING_BACKEND không hợp lệ: {backend} (chỉ nhận 'sentence-transformers' hoặc 'hash')")


def embedding_name(embedder) -> str:
    return getattr(embedder, "model_name", type(embedder).__name__)
