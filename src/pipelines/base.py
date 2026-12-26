"""Phần dùng chung của 3 pipeline: prompt sinh câu trả lời, ghép ngữ cảnh và định dạng kết quả.

Cả 3 pipeline dùng CÙNG prompt, CÙNG LLM, CÙNG số chunk cuối (TOP_K_FINAL) — chỉ khâu truy hồi khác nhau.
Mọi pipeline trả về cùng một dạng dict để phần đánh giá (RAGAS) và giao diện dùng chung được:

    {"method", "question", "answer", "contexts", "sources", "chunks", "latency", "timings", ...}
"""
import time

from src.data.chunker import Chunk, source_label
from src.llm import LLMNotConfigured, call_llm
from src.text import unique

NOT_FOUND = "Tôi không tìm thấy thông tin liên quan trong tài liệu."

ANSWER_PROMPT = """Bạn là trợ lý hỏi–đáp trên kho tài liệu học thuật tiếng Việt.
Chỉ dựa vào ngữ cảnh dưới đây để trả lời câu hỏi bằng tiếng Việt, ngắn gọn và chính xác.
- Không thêm thông tin không có trong ngữ cảnh.
- Nếu ngữ cảnh không đủ để trả lời, chỉ viết đúng câu: "{not_found}"
- Sau mỗi ý, ghi số trích đoạn làm nguồn trong ngoặc vuông, ví dụ [1] hoặc [2][3].

Ngữ cảnh:
{context}

Câu hỏi: {question}

Trả lời:"""

GRAPH_CONTEXT_HEADER = "=== Quan hệ từ đồ thị tri thức ==="
DOC_CONTEXT_HEADER = "=== Trích đoạn tài liệu ==="
GRAPH_FACT_PREFIX = "Quan hệ trong đồ thị tri thức: "


def build_context(chunks: list[Chunk], facts: list[str] | None = None, facts_last: bool = False) -> str:
    parts = []
    if facts:
        parts.append(GRAPH_CONTEXT_HEADER + "\n" + "\n".join(f"- {fact}" for fact in facts))
    if chunks:
        parts.append(DOC_CONTEXT_HEADER + "\n" + "\n\n".join(
            f"[{i}] Nguồn: {source_label(c.source, c.page)}\n{c.text}" for i, c in enumerate(chunks, 1)))
    if facts_last:
        parts.reverse()
    return "\n\n".join(parts) or "(Không tìm thấy ngữ cảnh liên quan)"


def answer_prompt(question: str, chunks: list[Chunk], facts: list[str] | None = None, facts_last: bool = False) -> str:
    return ANSWER_PROMPT.format(not_found=NOT_FOUND, context=build_context(chunks, facts, facts_last),
                                question=question)


class Pipeline:
    """Lớp cha: lớp con chỉ cần viết retrieve(question) → {"chunks": [...], "facts": [...], "timings": {...}, ...}."""

    key = ""
    method = ""

    def __init__(self, llm=None):
        self.llm = llm

    def __call__(self, question: str) -> dict:
        return self.query(question)

    def retrieve(self, question: str) -> dict:
        raise NotImplementedError

    def query(self, question: str, generate: bool = True) -> dict:
        """Chạy pipeline cho 1 câu hỏi. generate=False chỉ truy hồi (không gọi LLM) — để soi ngữ cảnh, không tốn quota."""
        start = time.perf_counter()
        retrieved = dict(self.retrieve(question))
        timings = dict(retrieved.pop("timings", {}))
        chunks = retrieved.pop("chunks")
        facts = retrieved.pop("facts", [])
        facts_last = retrieved.pop("facts_last", False)
        answer = ""
        if generate:
            t = time.perf_counter()
            answer = self.complete(answer_prompt(question, chunks, facts, facts_last))
            timings["generate"] = time.perf_counter() - t
        return self.make_result(question, answer, chunks, facts, timings, start, **retrieved)

    def complete(self, prompt: str) -> str:
        if self.llm is None:
            raise LLMNotConfigured("Cần LLM để sinh câu trả lời — cấu hình LLM_PROVIDER / LLM_MODEL / API key trong "
                                   ".env, hoặc chạy chế độ chỉ truy hồi")
        return call_llm(self.llm, prompt).strip()

    def make_result(self, question: str, answer: str, chunks: list[Chunk], facts: list[str], timings: dict,
                    start: float, **extra) -> dict:
        # Mỗi đường quan hệ là một phần tử riêng: RAGAS chấm precision/recall theo từng phần tử ngữ cảnh
        contexts = [GRAPH_FACT_PREFIX + fact for fact in facts] + [c.text for c in chunks]
        sources = unique(source_label(c.source, c.page) for c in chunks)
        result = {
            "method": self.method,
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "sources": sources,
            "chunks": [{"id": c.id, "source": c.source, "page": c.page} for c in chunks],
            "latency": round(time.perf_counter() - start, 3),
            "timings": {key: round(value, 3) for key, value in timings.items()},
        }
        result.update(extra)
        return result
