"""Chấm điểm bằng RAGAS: dùng LLM làm "giám khảo" đọc câu hỏi, ngữ cảnh, câu trả lời và đáp án chuẩn.

- faithfulness      : các ý trong câu trả lời có được ngữ cảnh truy hồi ủng hộ không (chống bịa)
- answer_relevancy  : câu trả lời có đúng trọng tâm câu hỏi không
- context_precision : các ngữ cảnh truy hồi có liên quan, và cái liên quan có đứng đầu không
- context_recall    : ngữ cảnh truy hồi có chứa đủ thông tin của đáp án chuẩn không

Mặc định RAGAS gọi OpenAI. Ở đây truyền thẳng LLM giám khảo (JUDGE_MODEL) và embedding của dự án vào để không
phụ thuộc OpenAI. Viết cho API của ragas 0.2.x / 0.3.x (EvaluationDataset + LangchainLLMWrapper).
"""
import sys
import types

from src import config


def _patch_removed_vertexai():
    """ragas 0.3 import ChatVertexAI từ langchain_community, nhưng langchain-community 0.4 đã bỏ module đó.

    ragas chỉ dùng lớp này để kiểm tra isinstance (model có sinh nhiều câu trả lời một lần không), nên đăng ký
    một lớp rỗng là đủ — tránh phải hạ cả bộ LangChain về 0.3.
    """
    name = "langchain_community.chat_models.vertexai"
    try:
        __import__(name)
    except ImportError:
        stub = types.ModuleType(name)
        stub.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules[name] = stub


def _metrics():
    _patch_removed_vertexai()
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    # tên trong bảng kết quả của dự án → đối tượng metric của RAGAS
    return {"faithfulness": Faithfulness(), "answer_relevancy": ResponseRelevancy(),
            "context_precision": LLMContextPrecisionWithReference(), "context_recall": LLMContextRecall()}


def score_rows(rows: list[dict], judge_llm, embeddings, metrics: list[str] | None = None) -> list[dict]:
    """Chấm các dòng có câu trả lời; ghi điểm vào row["ragas"] = {metric: điểm}. Trả lại chính danh sách rows."""
    _patch_removed_vertexai()
    try:
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError as exc:
        raise RuntimeError("Chưa cài ragas: pip install \"ragas>=0.2,<0.4\"") from exc

    available = _metrics()
    names = [m for m in (metrics or config.RAGAS_METRICS) if m in available]
    targets = [r for r in rows if not r.get("error") and r.get("answer") and r.get("contexts")]
    if not targets or not names:
        return rows

    dataset = EvaluationDataset.from_list([{
        "user_input": r["question"],
        "response": r["answer"],
        "retrieved_contexts": r["contexts"],
        "reference": r.get("ground_truth") or "",
    } for r in targets])
    result = evaluate(dataset, metrics=[available[n] for n in names],
                      llm=LangchainLLMWrapper(judge_llm), embeddings=LangchainEmbeddingsWrapper(embeddings),
                      run_config=RunConfig(max_workers=config.RAGAS_MAX_WORKERS, timeout=180),
                      show_progress=True, raise_exceptions=False)
    table = result.to_pandas()
    for name in names:
        column = available[name].name  # tên cột RAGAS dùng, VD "llm_context_precision_with_reference"
        if column not in table:
            continue
        for row, value in zip(targets, table[column].tolist()):
            row.setdefault("ragas", {})[name] = None if value != value else round(float(value), 4)  # NaN → None
    return rows
