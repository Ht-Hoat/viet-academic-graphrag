"""Re-ranking: chấm lại độ liên quan giữa câu hỏi và từng chunk ứng viên.

Vector search (bi-encoder) mã hoá câu hỏi và chunk RIÊNG RẼ rồi so vector — nhanh nhưng thô.
Cross-encoder đọc câu hỏi và chunk CÙNG LÚC trong một lượt nên chấm chính xác hơn, đổi lại chậm hơn —
vì vậy chỉ dùng nó để xếp hạng lại TOP_K_RETRIEVE ứng viên, không quét cả kho.

- CrossEncoderReranker: model thật (mặc định BAAI/bge-reranker-v2-m3, đa ngữ). Lần đầu tải ~2 GB.
- LexicalReranker: đếm từ chung — CHỈ để chạy test / chạy thử, không dùng cho thực nghiệm.
"""
from src import config
from src.text import content_tokens


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = None, max_length: int | None = None, batch_size: int | None = None):
        self.name = model_name or config.RERANK_MODEL
        self.max_length = max_length or config.RERANK_MAX_LENGTH
        self.batch_size = batch_size or config.RERANK_BATCH_SIZE
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError("Cần sentence-transformers: pip install sentence-transformers") from exc
            self._model = CrossEncoder(self.name, max_length=self.max_length, device=config.EMBEDDING_DEVICE)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict([(query, text) for text in texts], batch_size=self.batch_size)
        return [float(s) for s in scores]


class LexicalReranker:
    name = "lexical"

    def score(self, query: str, texts: list[str]) -> list[float]:
        query_tokens = content_tokens(query)
        if not query_tokens:
            return [0.0] * len(texts)
        return [len(query_tokens & content_tokens(text)) / len(query_tokens) for text in texts]


def get_reranker(backend: str | None = None):
    backend = (backend or config.RERANKER_BACKEND).lower()
    if backend == "lexical":
        return LexicalReranker()
    if backend == "cross-encoder":
        return CrossEncoderReranker()
    raise ValueError(f"RERANKER_BACKEND không hợp lệ: {backend} (chỉ nhận 'cross-encoder' hoặc 'lexical')")
