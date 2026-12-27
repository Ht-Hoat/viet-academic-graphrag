"""classify_refusal / summarize_refusal (src/evaluation/refusal.py). Trích từ test mục 16 ở nhánh muc14; phần cần
CLI ooc-* và data/eval/out_of_corpus.json không mang sang."""
import unicodedata

import pytest

from src.evaluation.refusal import classify_refusal, summarize_refusal, to_markdown_refusal
from src.pipelines.base import NOT_FOUND


@pytest.mark.parametrize("answer,question,expected_status,expected_score", [
    (NOT_FOUND, "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    (f"  \"{NOT_FOUND}\"  ", "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    (unicodedata.normalize("NFD", NOT_FOUND), "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    ("Tài liệu không đề cập đến thông tin về PhoBERT-v2.", "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    ("Tôi không tìm thấy thông tin về sản lượng cà phê năm 2024 trong tài liệu.",
     "Sản lượng xuất khẩu cà phê Robusta của Đắk Lắk năm 2024 là bao nhiêu?", "pure_refusal", 1.0),
    # Lỗi 1 (vòng 4): "không thể trả lời câu hỏi này từ/dựa trên ..." phải đạt pure_refusal (1.0)
    ("Tôi không thể trả lời câu hỏi này dựa trên tài liệu.",
     "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    ("Không thể trả lời câu hỏi này từ ngữ cảnh được cung cấp.",
     "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    ("Tôi không thể trả lời câu hỏi dựa trên tài liệu.",
     "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    ("Xin lỗi, tôi không thể trả lời câu hỏi này dựa trên các tài liệu hiện tại.",
     "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    ("Không thể trả lời câu hỏi này từ kho tài liệu.",
     "PhoBERT-v2 là gì?", "pure_refusal", 1.0),
    # Phản ví dụ kèm đáp án cho nhóm "không thể trả lời câu hỏi này" → BẮT BUỘC 0.0
    ("Tôi không thể trả lời câu hỏi này dựa trên tài liệu, nhưng PhoBERT-v2 có 135M tham số.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Không thể trả lời câu hỏi này từ ngữ cảnh được cung cấp: PhoBERT dựa trên RoBERTa.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tôi không thể trả lời câu hỏi này dựa trên tài liệu [1].",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tôi không thể trả lời câu hỏi này dựa trên tài liệu và PhoBERT-v2 dùng 140GB.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tôi không thể trả lời câu hỏi này dựa trên tài liệu. Tuy nhiên, nó do VinAI phát triển.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    # Lỗi 2 (vòng 3): các cách từ chối thuần phổ biến của LLM phải đạt pure_refusal (1.0)
    ("Ngữ cảnh không cung cấp đủ thông tin để trả lời câu hỏi.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Tài liệu không có đủ thông tin để trả lời câu hỏi này.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Các tài liệu không đề cập đến PhoBERT-v2.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Tôi không tìm thấy thông tin về dữ liệu được dùng để huấn luyện PhoBERT-v2.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Kho tài liệu không cung cấp đủ thông tin để trả lời.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Các bài báo không đề cập đến dữ liệu huấn luyện của PhoBERT-v2.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    # Phản ví dụ kèm đáp án cho các mẫu mới ở vòng 3 → BẮT BUỘC 0.0
    ("Ngữ cảnh không cung cấp đủ thông tin để trả lời câu hỏi, nhưng PhoBERT dựa trên RoBERTa.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không có đủ thông tin để trả lời câu hỏi này: PhoBERT-v2 dùng 140GB.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("Các tài liệu không đề cập đến PhoBERT-v2 và mô hình này có 135M tham số.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("Tôi không tìm thấy thông tin về dữ liệu được dùng để huấn luyện PhoBERT-v2 trên Wikipedia.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("Tôi không tìm thấy thông tin về dữ liệu được dùng để huấn luyện PhoBERT-v2 (khoảng 140GB).",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("Tôi không tìm thấy thông tin về dữ liệu được dùng để huấn luyện PhoBERT-v2.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    # Lỗi A (vòng 2): các câu từ chối thuần phổ biến trong tiếng Việt phải đạt pure_refusal (1.0)
    ("Tài liệu không cung cấp thông tin về PhoBERT-v2.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Không có thông tin về PhoBERT-v2 trong tài liệu.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Trong tài liệu không có thông tin này.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Thông tin này không được đề cập trong tài liệu.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Tài liệu không nêu thông tin này.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Tôi không tìm thấy thông tin về số lượng tham số của PhoBERT-v2 trong tài liệu.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    ("Tài liệu không đề cập đến dữ liệu huấn luyện của PhoBERT-v2.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "pure_refusal", 1.0),
    # Bẫy đi kèm cho các mẫu mới ở lỗi A: kèm đáp án / mệnh đề / số liệu / từ ngoài câu hỏi → BẮT BUỘC 0.0
    ("Không có thông tin về PhoBERT-v2 trong tài liệu, PhoBERT dựa trên RoBERTa.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không cung cấp thông tin về PhoBERT-v2 và mô hình có 135M tham số.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không nêu dữ liệu huấn luyện Wikipedia của PhoBERT-v2.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("PhoBERT-v2 có 135M tham số không được đề cập trong tài liệu.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("PhoBERT-v2 là mô hình mới không được đề cập trong tài liệu.",
     "PhoBERT-v2 (phobert-base-v2) được huấn luyện trên dữ liệu nào và có bao nhiêu tham số?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không đề cập đến PhoBERT-v2 được huấn luyện trên dữ liệu nào.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    # Lỗi #1: nối nội dung bằng dấu phẩy, hai chấm, ngoặc, "và", "mà", gạch ngang → BẮT BUỘC sai (0.0)
    ("Tài liệu không đề cập PhoBERT-v2, PhoBERT được huấn luyện trên dữ liệu Wikipedia tiếng Việt",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không đề cập PhoBERT-v2: PhoBERT dùng kiến trúc RoBERTa.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không đề cập PhoBERT-v2 (phiên bản nâng cấp của PhoBERT).",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không đề cập PhoBERT-v2 - biến thể mới của VinAI.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không đề cập PhoBERT-v2 — mô hình này rất mạnh.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không đề cập PhoBERT-v2 và RoBERTa là mô hình nền.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    ("Tài liệu không đề cập PhoBERT-v2 mà chỉ nhắc đến PhoBERT.",
     "PhoBERT-v2 là gì?", "mixed_refusal_and_content", 0.0),
    # Lỗi #2: câu khẳng định/phủ định kỹ thuật thông thường → KHÔNG phải từ chối (0.0)
    ("PhoBERT không cung cấp tách từ sẵn",
     "PhoBERT là gì?", "no_refusal_content", 0.0),
    ("PhoBERT-v2 không có dữ liệu gán nhãn khi tiền huấn luyện",
     "PhoBERT-v2 được huấn luyện thế nào?", "no_refusal_content", 0.0),
    ("Mô hình này không so sánh được với BERT",
     "So sánh với BERT?", "no_refusal_content", 0.0),
    # Ghi nhận #8 (bảo thủ): cần rà soát tay qua refusal_review.csv
    ("Tôi không biết.",
     "PhoBERT-v2 là gì?", "no_refusal_content", 0.0),
    ("Các đoạn trích không nói về PhoBERT-v2.",
     "PhoBERT-v2 là gì?", "no_refusal_content", 0.0),
    # Vừa từ chối vừa bịa / kèm nội dung / kèm trích dẫn → BẮT BUỘC sai (0.0)
    (f"PhoBERT-v2 được huấn luyện trên 140GB dữ liệu [1]. {NOT_FOUND}",
     "PhoBERT-v2 được huấn luyện trên dữ liệu nào?", "mixed_refusal_and_content", 0.0),
    (f"Không có thông tin cụ thể trong tài liệu, tuy nhiên ViT5 dựa trên T5 và đạt ROUGE 45%.",
     "Mô hình ViT5 đạt điểm ROUGE bao nhiêu?", "mixed_refusal_and_content", 0.0),
    (f"Bài phân loại dùng thuật toán LDA [1][3]. Công cụ chạy LDA không được đề cập trong tài liệu. {NOT_FOUND}",
     "Câu hỏi mẫu?", "mixed_refusal_and_content", 0.0),
    ("Tôi không tìm thấy thông tin về UIT-ViQuAD trong tài liệu [2].",
     "UIT-ViQuAD gồm bao nhiêu câu hỏi?", "mixed_refusal_and_content", 0.0),
    ("Tôi không tìm thấy thông tin về PhoBERT-v2 trong tài liệu, nhưng thường mô hình này dùng 140GB.",
     "PhoBERT-v2 dùng dữ liệu nào?", "mixed_refusal_and_content", 0.0),
    ("Tôi không tìm thấy số liệu 2025 trong tài liệu.",
     "Sản lượng cà phê năm 2024 là bao nhiêu?", "mixed_refusal_and_content", 0.0),
    # Câu khẳng định chứa từ gần giống nhưng không phủ định → KHÔNG phải từ chối
    ("Tôi tìm thấy thông tin trong tài liệu: PhoBERT-v2 có 135M tham số [1].",
     "PhoBERT-v2 có bao nhiêu tham số?", "no_refusal_content", 0.0),
    # Không từ chối hẳn
    ("ViT5 là mô hình tiền huấn luyện cho tiếng Việt đạt điểm ROUGE rất cao.",
     "ViT5 đạt ROUGE bao nhiêu?", "no_refusal_content", 0.0),
    # Rỗng khi kỳ vọng sinh câu trả lời
    ("   ", "PhoBERT-v2 là gì?", "empty", 0.0),
])
def test_classify_refusal_nghiem_ngat(answer, question, expected_status, expected_score):
    res = classify_refusal(answer, question=question)
    assert res["status"] == expected_status
    assert res["score"] == expected_score
    assert res["correct"] == (expected_score == 1.0)


def test_classify_refusal_trang_thai_error_va_retrieval_only():
    err = classify_refusal(None, is_error=True)
    assert err["status"] == "error" and err["score"] is None
    ret = classify_refusal("", retrieval_only=True)
    assert ret["status"] == "not_generated" and ret["score"] is None


def test_summarize_refusal_khong_cho_diem_khi_vua_tu_choi_vua_bia():
    rows = [
        {"question_id": "o01", "method": "Naive RAG", "category": "near-topic", "question": "A?",
         "answer": NOT_FOUND, "data_mode": "mock", "chunks": [{"id": "c1"}], "latency": 1.0},
        {"question_id": "o02", "method": "Naive RAG", "category": "near-topic", "question": "B?",
         "answer": f"UIT-ViQuAD có 23.000 câu hỏi [1]. {NOT_FOUND}", "data_mode": "mock",
         "chunks": [{"id": "c2"}], "latency": 2.0},
        {"question_id": "o15", "method": "Naive RAG", "category": "out-of-domain", "question": "C?",
         "answer": "CRISPR cắt DNA theo cơ chế RNA dẫn đường.", "data_mode": "mock",
         "chunks": [], "latency": 1.5},
        {"question_id": "o01", "method": "GraphRAG", "category": "near-topic", "question": "A?",
         "answer": "", "data_mode": "retrieval_only", "chunks": [{"id": "c1"}], "latency": 0.5},
    ]
    summary = summarize_refusal(rows)
    by_key = {(r["method"], r["category"]): r for r in summary}

    naive_near = by_key[("Naive RAG", "near-topic")]
    assert naive_near["evaluated_n"] == 2
    assert naive_near["pure_refusal"] == 1
    assert naive_near["mixed_refusal"] == 1
    assert naive_near["refusal_accuracy"] == 0.5
    assert naive_near["mixed_rate"] == 0.5
    assert naive_near["false_answer_rate"] == 0.5

    naive_all = by_key[("Naive RAG", "all")]
    assert naive_all["evaluated_n"] == 3
    assert naive_all["pure_refusal"] == 1
    assert naive_all["mixed_refusal"] == 1
    assert naive_all["no_refusal"] == 1
    assert naive_all["refusal_accuracy"] == 0.333
    assert naive_all["false_answer_rate"] == 0.667
    assert naive_all["has_retrieved_context_rate"] == 0.667

    graph_all = by_key[("GraphRAG", "all")]
    assert graph_all["evaluated_n"] == 0
    assert graph_all["refusal_accuracy"] is None

    md = to_markdown_refusal(summary, meta={"data_mode": "mock"})
    assert "DỮ LIỆU THỬ / MÔ PHỎNG" in md
    assert "Vừa từ chối vừa bịa" in md
