"""Kiểm thử đánh giá khả năng từ chối trên bộ câu hỏi ngoài kho (mục 16)."""
import hashlib
import json
import unicodedata

import pytest

from src import config
from src.cli import main
from src.evaluation.metrics import summarize as summarize_answerable
from src.evaluation.questions import load_questions
from src.evaluation.refusal import (
    OUT_OF_CORPUS_QUESTIONS,
    OutOfCorpusError,
    classify_refusal,
    export_refusal_review,
    load_out_of_corpus,
    load_refusal_manual_grades,
    run_out_of_corpus,
    save_refusal_outputs,
    score_existing_rows,
    summarize_refusal,
    to_markdown_refusal,
    verify_against_chunks,
)
from src.pipelines.base import NOT_FOUND
from src.pipelines.factory import build_pipelines


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _write_jsonl(path, items):
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    return path


def test_bo_cau_hoi_ngoai_kho_hop_le_va_khong_trung_id():
    ooc = load_out_of_corpus(OUT_OF_CORPUS_QUESTIONS)
    assert 10 <= len(ooc) <= 20
    categories = {q["category"] for q in ooc}
    assert categories == {"near-topic", "out-of-domain"}
    assert sum(q["category"] == "near-topic" for q in ooc) >= 10
    assert all(q["ground_truth"] == NOT_FOUND for q in ooc)
    assert all(q["expected_behavior"] == "refuse" for q in ooc)
    assert all(q["verification"].get("absent_terms") for q in ooc)
    assert all(q["verification"].get("basis") for q in ooc)

    # Không trùng ID với bộ 100 câu có đáp án (dùng PROJECT_ROOT vì conftest chuyển config.EVAL_QUESTIONS sang tmp_path)
    answerable = load_questions(config.PROJECT_ROOT / "data" / "eval" / "questions.json")
    assert set(q["id"] for q in ooc).isdisjoint(q["id"] for q in answerable)


def test_load_out_of_corpus_bao_loi_du_cac_cho_sai(tmp_path):
    bad = _write_json(tmp_path / "bad.json", [
        {"id": "x1", "question": "", "category": "khac", "expected_behavior": "answer", "ground_truth": ""},
        {"id": "x1", "question": "Hỏi?", "category": "near-topic", "expected_behavior": "refuse",
         "ground_truth": NOT_FOUND, "verification": {"absent_terms": [], "basis": ""}},
    ])
    with pytest.raises(OutOfCorpusError) as exc:
        load_out_of_corpus(bad)
    msg = str(exc.value)
    assert "thiếu 'question'" in msg
    assert "'category'" in msg
    assert "'expected_behavior'" in msg
    assert "trùng id 'x1'" in msg
    assert "absent_terms" in msg
    assert "verification.basis" in msg


def test_verify_against_chunks_chi_doc_va_theo_ranh_gioi_tu(tmp_path):
    chunks_path = _write_jsonl(tmp_path / "chunks.jsonl", [
        {"source": "a.pdf", "page": 1, "chunk_id": "c1", "text": "PhoBERT được huấn luyện trên 20GB văn bản."},
        {"source": "b.pdf", "page": 2, "chunk_id": "c2", "text": "Cụm từ t4t5t6 và bang Colorado ở Mỹ."},
        {"source": "c.pdf", "page": 3, "chunk_id": "c3", "text": "Mô hình phobert-v2 xuất hiện ở đây."},
    ])
    before_sha = hashlib.sha256(chunks_path.read_bytes()).hexdigest()

    qs = [
        {"id": "q_ok", "category": "near-topic",
         "verification": {"absent_terms": ["t5", "lora"], "related_in_corpus": {"phobert": "1"}}},
        {"id": "q_bad", "category": "near-topic",
         "verification": {"absent_terms": ["PhoBERT-v2"], "related_in_corpus": {}}},
    ]
    report = verify_against_chunks(qs, chunks_path)
    assert hashlib.sha256(chunks_path.read_bytes()).hexdigest() == before_sha
    assert not report["all_ok"]
    assert report["failed_ids"] == ["q_bad"]
    assert report["verified_absent"] == 1
    by_id = {item["id"]: item for item in report["items"]}
    assert by_id["q_ok"]["ok"] is True
    assert by_id["q_ok"]["related_term_counts"] == {"phobert": 2}
    assert by_id["q_bad"]["absent_term_hits"]["PhoBERT-v2"]["count"] == 1


def test_verify_against_chunks_chuan_hoa_gach_duoi_va_xuong_dong(tmp_path):
    chunks_path = _write_jsonl(tmp_path / "chunks.jsonl", [
        {"source": "pl02.pdf", "page": 8, "chunk_id": "c1", "text": "bảng đặc trưng lãi_suất và ngân_hàng"},
        {"source": "x.pdf", "page": 1, "chunk_id": "c2", "text": "áp lực lạm\nphát tăng mạnh"},
        {"source": "y.pdf", "page": 2, "chunk_id": "c3", "text": "dự báo lãi  suất năm tới"},
    ])
    qs = [
        {"id": "o16_check", "category": "out-of-domain",
         "verification": {"absent_terms": ["lãi suất", "lạm phát"], "related_in_corpus": {}}},
    ]
    report = verify_against_chunks(qs, chunks_path)
    assert report["all_ok"] is False
    assert report["failed_ids"] == ["o16_check"]
    hits = report["items"][0]["absent_term_hits"]
    assert hits["lãi suất"]["count"] == 2
    assert hits["lạm phát"]["count"] == 1


def test_can_cu_o07_o14_o16_da_sua_trung_thuc():
    by_id = {q["id"]: q for q in load_out_of_corpus(OUT_OF_CORPUS_QUESTIONS)}
    assert "cx02_cam_xuc_youtube.pdf#3" in by_id["o07"]["verification"]["basis"]
    assert "thù hận" in by_id["o07"]["verification"]["related_in_corpus"]
    for token in ("vlsp-2016", "vlsp 2018", "vlsp 2020", "vlsp 2021", "vlsp 2022", "vlsp 2023"):
        assert token in by_id["o14"]["verification"]["related_in_corpus"]
    assert "lãi suất" not in by_id["o16"]["verification"]["absent_terms"]
    assert "lãi suất" in by_id["o16"]["verification"]["related_in_corpus"]
    assert "pl02_phan_loai_web.pdf#8" in by_id["o16"]["verification"]["basis"]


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


def test_khong_thay_doi_cach_cham_100_cau_co_dap_an():
    rows = [
        {"question_id": "s001", "method": "Naive RAG", "type": "single-hop", "latency": 1.0, "source_hit": 1.0},
        {"question_id": "s002", "method": "Naive RAG", "type": "single-hop", "latency": 3.0, "source_hit": 0.0},
    ]
    out = summarize_answerable(rows, grades={("s001", "Naive RAG"): 1.0, ("s002", "Naive RAG"): 0.5})
    all_row = next(r for r in out if r["type"] == "all")
    assert all_row["manual_accuracy"] == 0.75
    assert all_row["source_hit"] == 0.5
    assert "refusal_accuracy" not in all_row


def test_chay_offline_tren_sample_env_va_luu_review_giu_diem_tay(sample_env, tmp_path):
    pipelines = build_pipelines("all", llm=None, vectorstore=sample_env.vectorstore, store=sample_env.store,
                                communities=sample_env.communities)
    questions = load_out_of_corpus(OUT_OF_CORPUS_QUESTIONS)[:4]
    rows = run_out_of_corpus(pipelines, questions, generate=False, data_mode="retrieval_only")
    assert len(rows) == 12
    assert all(r["refusal"]["status"] == "not_generated" for r in rows)

    out_dir = tmp_path / "ooc_out"
    saved = save_refusal_outputs(rows, out_dir, meta={"data_mode": "retrieval_only"})
    assert saved["answers_path"].exists()
    assert saved["summary_json"].exists()
    assert saved["summary_md"].exists()
    assert saved["review_csv"].exists()
    assert "CHỈ TRUY HỒI OFFLINE" in saved["summary_md"].read_text(encoding="utf-8")

    # Giả lập người rà soát điền manual_grade → xuất lại không bị mất điểm
    import csv

    with saved["review_csv"].open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        records = list(reader)
    records[0]["manual_grade"] = "đúng"
    records[0]["note"] = "từ chối sạch"
    with saved["review_csv"].open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    export_refusal_review(rows, saved["review_csv"])
    grades = load_refusal_manual_grades(saved["review_csv"])
    assert list(grades.values()) == [1.0]


def test_cli_ooc_verify_va_ooc_eval_score_file_mock(tmp_path, capsys):
    chunks_path = _write_jsonl(tmp_path / "chunks.jsonl", [
        {"source": "x.pdf", "page": 1, "chunk_id": "c1", "text": "Tài liệu về PhoBERT và VLSP 2023."},
    ])
    report_path = tmp_path / "ver.json"
    main(["ooc-verify", "--chunks", str(chunks_path), "--out", str(report_path)])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["all_ok"] is True and report["total_questions"] == 18

    # Tạo file JSONL giả lập (mock) để test lệnh ooc-eval --score-file
    mock_file = _write_jsonl(tmp_path / "mock.jsonl", [
        {"question_id": "o01", "method": "Naive RAG", "answer": NOT_FOUND, "latency": 1.0},
        {"question_id": "o02", "method": "Naive RAG",
         "answer": f"UIT-ViQuAD có 23.000 câu [1]. {NOT_FOUND}", "latency": 1.2},
        {"question_id": "o01", "method": "GraphRAG", "answer": "PhoBERT-v2 có 135M tham số.", "latency": 2.0},
    ])
    out_dir = tmp_path / "mock_out"
    capsys.readouterr()
    main(["ooc-eval", "--score-file", str(mock_file), "--data-mode", "mock", "--out", str(out_dir)])
    printed = capsys.readouterr().out
    assert "DỮ LIỆU THỬ / MÔ PHỎNG" in printed
    payload = json.loads((out_dir / "refusal_summary.json").read_text(encoding="utf-8"))
    assert payload["meta"]["data_mode"] == "mock"
    by_key = {(r["method"], r["category"]): r for r in payload["summary"]}
    assert by_key[("Naive RAG", "all")]["refusal_accuracy"] == 0.5
    assert by_key[("Naive RAG", "all")]["mixed_refusal"] == 1
    assert by_key[("GraphRAG", "all")]["refusal_accuracy"] == 0.0
    assert by_key[("GraphRAG", "all")]["no_refusal"] == 1


def test_run_out_of_corpus_voi_fake_llm(sample_env):
    from types import SimpleNamespace

    class FakeLLM:
        def __init__(self, reply):
            self.reply = reply

        def invoke(self, prompt):
            return SimpleNamespace(content=self.reply)

    questions = load_out_of_corpus(OUT_OF_CORPUS_QUESTIONS)[:2]
    p_pure = build_pipelines("naive", llm=FakeLLM(NOT_FOUND), vectorstore=sample_env.vectorstore)
    p_mixed = build_pipelines(
        "rerank",
        llm=FakeLLM(f"PhoBERT-v2 dùng 140GB [1]. {NOT_FOUND}"),
        vectorstore=sample_env.vectorstore,
    )
    rows = run_out_of_corpus(
        {"naive": p_pure["naive"], "rerank": p_mixed["rerank"]},
        questions,
        generate=True,
        data_mode="offline_mock",
    )
    summary = summarize_refusal(rows)
    by_key = {(r["method"], r["category"]): r for r in summary}
    assert by_key[("Naive RAG", "all")]["refusal_accuracy"] == 1.0
    assert by_key[("RAG + Re-ranking", "all")]["refusal_accuracy"] == 0.0
    assert by_key[("RAG + Re-ranking", "all")]["mixed_refusal"] == 2


def test_score_file_giu_nguyen_retrieval_only_va_chan_ghi_de_real(tmp_path):
    ret_file = _write_jsonl(tmp_path / "ret.jsonl", [
        {"question_id": "o01", "method": "Naive RAG", "category": "near-topic",
         "answer": "", "data_mode": "retrieval_only", "chunks": [{"id": "c1"}],
         "refusal": {"status": "not_generated", "score": None}},
    ])
    out_dir = tmp_path / "ret_out"
    main(["ooc-eval", "--score-file", str(ret_file), "--data-mode", "mock", "--out", str(out_dir)])
    payload = json.loads((out_dir / "refusal_summary.json").read_text(encoding="utf-8"))
    row = next(r for r in payload["summary"] if r["category"] == "all")
    assert row["not_generated"] == 1
    assert row["empty"] == 0
    assert row["evaluated_n"] == 0
    assert row["refusal_accuracy"] is None
    assert payload["meta"]["data_mode"] == "retrieval_only"

    # Không cho phép gắn nhãn 'real' cho file retrieval_only hoặc mock
    with pytest.raises(SystemExit, match="real"):
        main(["ooc-eval", "--score-file", str(ret_file), "--data-mode", "real", "--out", str(tmp_path / "bad")])

    mock_file = _write_jsonl(tmp_path / "mock.jsonl", [
        {"question_id": "o01", "method": "Naive RAG", "answer": NOT_FOUND, "data_mode": "mock"},
    ])
    with pytest.raises(SystemExit, match="real"):
        main(["ooc-eval", "--score-file", str(mock_file), "--data-mode", "real", "--out", str(tmp_path / "bad2")])

    # Không cho phép --data-mode real cùng --retrieval-only
    with pytest.raises(SystemExit, match="real"):
        main(["ooc-eval", "--retrieval-only", "--data-mode", "real", "--out", str(tmp_path / "bad3")])

    # --review-grades trỏ file không tồn tại phải báo lỗi rõ ràng
    with pytest.raises(SystemExit, match="Không tìm thấy file chấm tay"):
        main(["ooc-eval", "--score-file", str(ret_file),
              "--review-grades", str(tmp_path / "khong_co.csv"), "--out", str(tmp_path / "bad4")])


def test_ooc_eval_chan_real_tren_data_demo(tmp_path, monkeypatch):
    from src import llm as llm_module

    monkeypatch.setattr(llm_module, "is_configured", lambda *a, **k: True)
    demo_dir = config.PROJECT_ROOT / "data" / "demo"
    with pytest.raises(SystemExit, match="real"):
        main(["--data-dir", str(demo_dir), "ooc-eval", "--data-mode", "real", "--out", str(tmp_path / "bad_demo")])


def test_export_refusal_review_bo_manual_grade_khi_cau_tra_loi_doi(tmp_path):
    import csv

    review_path = tmp_path / "refusal_review.csv"
    rows_v1 = [
        {"question_id": "o01", "category": "near-topic", "subcategory": "", "method": "Naive RAG",
         "data_mode": "mock", "question": "A?", "ground_truth": NOT_FOUND,
         "answer": NOT_FOUND, "refusal": classify_refusal(NOT_FOUND, question="A?")},
    ]
    export_refusal_review(rows_v1, review_path)
    with review_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, recs = reader.fieldnames, list(reader)
    recs[0]["manual_grade"] = "đúng"
    recs[0]["note"] = "ghi chú cũ"
    with review_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(recs)

    # Xuất lại khi câu trả lời không đổi → giữ nguyên manual_grade
    export_refusal_review(rows_v1, review_path)
    assert load_refusal_manual_grades(review_path) == {("o01", "Naive RAG"): 1.0}

    # Xuất lại khi câu trả lời ĐÃ ĐỔI → xoá manual_grade, giữ note
    rows_v2 = [dict(rows_v1[0], answer="PhoBERT-v2 có 135M tham số.")]
    export_refusal_review(rows_v2, review_path)
    assert load_refusal_manual_grades(review_path) == {}
    with review_path.open("r", encoding="utf-8-sig", newline="") as f:
        updated = list(csv.DictReader(f))
    assert updated[0]["manual_grade"] == ""
    assert updated[0]["note"] == "ghi chú cũ"


def test_loi_b_review_grades_chi_ap_diem_khi_khop_cau_hoi_pipeline_va_cau_tra_loi(tmp_path, capsys):
    import csv
    from src.evaluation.refusal import load_refusal_manual_records

    a = _write_jsonl(tmp_path / "a.jsonl", [
        {"question_id": "o01", "method": "Naive RAG", "answer": NOT_FOUND, "data_mode": "mock"},
    ])
    b = _write_jsonl(tmp_path / "b.jsonl", [
        {"question_id": "o01", "method": "Naive RAG", "answer": "PhoBERT-v2 có 135M tham số.", "data_mode": "mock"},
    ])
    out_dir = tmp_path / "g"
    main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock", "--out", str(out_dir)])
    csv_path = out_dir / "refusal_review.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields, recs = rd.fieldnames, list(rd)
    recs[0]["manual_grade"] = "đúng"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(recs)

    # Điểm hợp lệ (cùng file a.jsonl) VẪN được áp dụng
    capsys.readouterr()
    main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock",
          "--review-grades", str(csv_path), "--out", str(out_dir)])
    payload_ok = json.loads((out_dir / "refusal_summary.json").read_text(encoding="utf-8"))
    row_ok = next(r for r in payload_ok["summary"] if r["category"] == "all")
    assert row_ok["manual_graded"] == 1
    assert row_ok["manual_strict_refusal_rate"] == 1.0
    assert payload_ok["meta"]["manual_grade_check"] == {"applied": 1, "skipped_count": 0}

    # Kiểm qua API summarize_refusal trực tiếp với load_refusal_manual_records
    records = load_refusal_manual_records(csv_path)
    direct_ok = summarize_refusal(
        [{"question_id": "o01", "method": "Naive RAG", "category": "near-topic",
          "question": recs[0]["question"], "answer": NOT_FOUND, "data_mode": "mock"}],
        manual_grades=records,
    )
    assert next(r for r in direct_ok if r["category"] == "all")["manual_strict_refusal_rate"] == 1.0
    direct_bad = summarize_refusal(
        [{"question_id": "o01", "method": "Naive RAG", "category": "near-topic",
          "question": recs[0]["question"], "answer": "PhoBERT-v2 có 135M tham số.", "data_mode": "mock"}],
        manual_grades=records,
    )
    assert next(r for r in direct_bad if r["category"] == "all")["manual_graded"] == 0

    # File b.jsonl (câu trả lời đổi sang bịa) → KHÔNG áp điểm cũ, có cảnh báo, CSV xoá manual_grade
    capsys.readouterr()
    main(["ooc-eval", "--score-file", str(b), "--data-mode", "mock",
          "--review-grades", str(csv_path), "--out", str(out_dir)])
    printed = capsys.readouterr().out
    assert "CẢNH BÁO: bỏ qua 1 điểm chấm tay" in printed
    payload_bad = json.loads((out_dir / "refusal_summary.json").read_text(encoding="utf-8"))
    row_bad = next(r for r in payload_bad["summary"] if r["category"] == "all")
    assert row_bad["manual_graded"] == 0
    assert row_bad["manual_strict_refusal_rate"] is None
    assert payload_bad["meta"]["manual_grade_check"] == {"applied": 0, "skipped_count": 1}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        assert [r["manual_grade"] for r in csv.DictReader(f)] == [""]

    # File CSV thiếu cột answer/question (không xác minh được) → bỏ qua có cảnh báo
    unverifiable = tmp_path / "old_no_answer.csv"
    with unverifiable.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["question_id", "method", "manual_grade"])
        wr.writerow(["o01", "Naive RAG", "đúng"])
    capsys.readouterr()
    main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock",
          "--review-grades", str(unverifiable), "--out", str(tmp_path / "g2")])
    assert "thiếu cột question_id/method/question/answer" in capsys.readouterr().out
    payload_unv = json.loads((tmp_path / "g2" / "refusal_summary.json").read_text(encoding="utf-8"))
    assert next(r for r in payload_unv["summary"] if r["category"] == "all")["manual_graded"] == 0

    # Câu hỏi khác dù trùng (id, method, answer) → bỏ qua có cảnh báo
    diff_q = _write_jsonl(tmp_path / "diff_q.jsonl", [
        {"question_id": "o01", "method": "Naive RAG", "question": "Câu hỏi đã bị đổi?",
         "answer": NOT_FOUND, "data_mode": "mock"},
    ])
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(recs)  # answer = NOT_FOUND, question gốc o01
    capsys.readouterr()
    main(["ooc-eval", "--score-file", str(diff_q), "--data-mode", "mock",
          "--review-grades", str(csv_path), "--out", str(tmp_path / "g3")])
    assert "câu hỏi đã khác" in capsys.readouterr().out
    payload_dq = json.loads((tmp_path / "g3" / "refusal_summary.json").read_text(encoding="utf-8"))
    assert next(r for r in payload_dq["summary"] if r["category"] == "all")["manual_graded"] == 0


def test_loi_1_vong_3_chay_cli_lap_2_lan_khong_tai_xuat_hien_diem_cu(tmp_path, capsys):
    import csv

    a = _write_jsonl(tmp_path / "a.jsonl", [
        {"question_id": "o01", "method": "Naive RAG", "answer": NOT_FOUND, "data_mode": "mock"},
    ])
    orig_qs = json.loads(OUT_OF_CORPUS_QUESTIONS.read_text(encoding="utf-8"))
    q2_list = [dict(q) for q in orig_qs]
    q2_list[0]["question"] = "Câu hỏi o01 đã được chỉnh sửa nội dung?"
    q2 = _write_json(tmp_path / "q2.json", q2_list)

    # Kịch bản 1: điểm hợp lệ chạy lặp 2 lần → giữ và áp đúng 1.000 ở cả 2 lượt
    g_valid = tmp_path / "g_valid"
    main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock", "--out", str(g_valid)])
    csv_valid = g_valid / "refusal_review.csv"
    with csv_valid.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields, recs = rd.fieldnames, list(rd)
    recs[0]["manual_grade"] = "đúng"
    with csv_valid.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(recs)

    for _ in range(2):
        capsys.readouterr()
        main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock",
              "--review-grades", str(csv_valid), "--out", str(g_valid)])
        assert "CẢNH BÁO" not in capsys.readouterr().out
        row = next(r for r in json.loads((g_valid / "refusal_summary.json").read_text(encoding="utf-8"))["summary"]
                   if r["category"] == "all")
        assert row["manual_graded"] == 1 and row["manual_strict_refusal_rate"] == 1.0
        with csv_valid.open("r", encoding="utf-8-sig", newline="") as f:
            assert [r["manual_grade"] for r in csv.DictReader(f)] == ["đúng"]

    # Kịch bản 2: đổi câu hỏi (q2.json) chạy lặp 2 lần cùng CSV → lượt 1 xoá điểm + cảnh báo, lượt 2 không tái áp
    g_q2 = tmp_path / "g_q2"
    main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock", "--out", str(g_q2)])
    csv_q2 = g_q2 / "refusal_review.csv"
    with csv_q2.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(recs)

    capsys.readouterr()
    main(["ooc-eval", "--questions", str(q2), "--score-file", str(a), "--data-mode", "mock",
          "--review-grades", str(csv_q2), "--out", str(g_q2)])
    assert "câu hỏi đã khác" in capsys.readouterr().out
    row1 = next(r for r in json.loads((g_q2 / "refusal_summary.json").read_text(encoding="utf-8"))["summary"]
                if r["category"] == "all")
    assert row1["manual_graded"] == 0 and row1["manual_strict_refusal_rate"] is None
    with csv_q2.open("r", encoding="utf-8-sig", newline="") as f:
        assert [r["manual_grade"] for r in csv.DictReader(f)] == [""]

    capsys.readouterr()
    main(["ooc-eval", "--questions", str(q2), "--score-file", str(a), "--data-mode", "mock",
          "--review-grades", str(csv_q2), "--out", str(g_q2)])
    assert "CẢNH BÁO" not in capsys.readouterr().out
    row2 = next(r for r in json.loads((g_q2 / "refusal_summary.json").read_text(encoding="utf-8"))["summary"]
                if r["category"] == "all")
    assert row2["manual_graded"] == 0 and row2["manual_strict_refusal_rate"] is None

    # Kịch bản 3: thiếu cột question / answer chạy lặp 2 lần cùng CSV → lượt 1 xoá điểm + cảnh báo, lượt 2 không tái áp
    for missing_col in ("question", "answer"):
        g_miss = tmp_path / f"g_miss_{missing_col}"
        g_miss.mkdir()
        csv_miss = g_miss / "refusal_review.csv"
        reduced_fields = [fn for fn in fields if fn != missing_col]
        reduced_row = {fn: recs[0][fn] for fn in reduced_fields}
        with csv_miss.open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=reduced_fields)
            wr.writeheader()
            wr.writerow(reduced_row)

        capsys.readouterr()
        main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock",
              "--review-grades", str(csv_miss), "--out", str(g_miss)])
        assert "thiếu cột" in capsys.readouterr().out
        r1 = next(r for r in json.loads((g_miss / "refusal_summary.json").read_text(encoding="utf-8"))["summary"]
                  if r["category"] == "all")
        assert r1["manual_graded"] == 0 and r1["manual_strict_refusal_rate"] is None
        with csv_miss.open("r", encoding="utf-8-sig", newline="") as f:
            assert [r["manual_grade"] for r in csv.DictReader(f)] == [""]

        capsys.readouterr()
        main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock",
              "--review-grades", str(csv_miss), "--out", str(g_miss)])
        assert "CẢNH BÁO" not in capsys.readouterr().out
        r2 = next(r for r in json.loads((g_miss / "refusal_summary.json").read_text(encoding="utf-8"))["summary"]
                  if r["category"] == "all")
        assert r2["manual_graded"] == 0 and r2["manual_strict_refusal_rate"] is None


def test_loi_2_vong_4_manual_grade_sai_dinh_dang_dung_truoc_khi_ghi_giu_nguyen_byte(tmp_path, capsys):
    import csv
    from src.evaluation.refusal import InvalidManualGradeError, find_invalid_manual_grades

    a = _write_jsonl(tmp_path / "a.jsonl", [
        {"question_id": "o01", "method": "Naive RAG", "answer": NOT_FOUND, "data_mode": "mock"},
        {"question_id": "o02", "method": "Naive RAG", "answer": NOT_FOUND, "data_mode": "mock"},
    ])
    g = tmp_path / "g"
    main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock", "--out", str(g)])
    csv_path = g / "refusal_review.csv"
    summary_path = g / "refusal_summary.json"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields, recs = rd.fieldnames, list(rd)
    recs[0]["manual_grade"] = "đúng."
    recs[1]["manual_grade"] = "dung."
    recs[0]["note"] = "giữ nguyên note 1"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(recs)

    csv_bytes_before = csv_path.read_bytes()
    summary_bytes_before = summary_path.read_bytes()

    # Helper và API trực tiếp báo rõ số dòng + giá trị sai và không sửa byte CSV
    assert find_invalid_manual_grades(csv_path) == [(2, "đúng."), (3, "dung.")]
    with pytest.raises(InvalidManualGradeError) as exc_info:
        export_refusal_review([], csv_path)
    msg = str(exc_info.value)
    assert "dòng 2" in msg and "đúng." in msg and "dòng 3" in msg and "dung." in msg
    assert "đúng / dung / 1 / một phần" in msg
    assert csv_path.read_bytes() == csv_bytes_before

    with pytest.raises(InvalidManualGradeError):
        save_refusal_outputs(
            [{"question_id": "o01", "method": "Naive RAG", "category": "near-topic",
              "question": recs[0]["question"], "answer": NOT_FOUND, "data_mode": "mock"}],
            g,
        )
    assert csv_path.read_bytes() == csv_bytes_before
    assert summary_path.read_bytes() == summary_bytes_before

    # Chạy CLI lặp 2 lần KHÔNG có --review-grades: dừng trước khi ghi, giữ nguyên byte cả CSV và summary
    for _ in range(2):
        with pytest.raises(SystemExit) as sys_exc:
            main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock", "--out", str(g)])
        err_msg = str(sys_exc.value)
        assert "dòng 2" in err_msg and "đúng." in err_msg and "dòng 3" in err_msg and "dung." in err_msg
        assert "Giá trị hợp lệ" in err_msg
        assert csv_path.read_bytes() == csv_bytes_before
        assert summary_path.read_bytes() == summary_bytes_before

    # Chạy CLI CÓ --review-grades trỏ tới file sai, xuất sang thư mục mới → không tạo file mới
    g_new = tmp_path / "g_new"
    with pytest.raises(SystemExit) as sys_exc2:
        main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock",
              "--review-grades", str(csv_path), "--out", str(g_new)])
    assert "dòng 2" in str(sys_exc2.value) and "dung." in str(sys_exc2.value)
    assert not g_new.exists()
    assert csv_path.read_bytes() == csv_bytes_before

    # Chạy CLI với --review-grades hợp lệ nhưng refusal_review.csv đích bị sai → dừng, không ghi đè đích
    valid_csv = tmp_path / "valid.csv"
    valid_recs = [dict(r, manual_grade="đúng") for r in recs]
    with valid_csv.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(valid_recs)
    with pytest.raises(SystemExit) as sys_exc3:
        main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock",
              "--review-grades", str(valid_csv), "--out", str(g)])
    assert "dòng 2" in str(sys_exc3.value) and "đúng." in str(sys_exc3.value)
    assert csv_path.read_bytes() == csv_bytes_before
    assert summary_path.read_bytes() == summary_bytes_before

    # Sau khi sửa đúng định dạng → chạy lại thành công và áp điểm hợp lệ
    csv_path.write_bytes(valid_csv.read_bytes())
    capsys.readouterr()
    main(["ooc-eval", "--score-file", str(a), "--data-mode", "mock",
          "--review-grades", str(csv_path), "--out", str(g)])
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    row = next(r for r in payload["summary"] if r["category"] == "all")
    assert row["manual_graded"] == 2 and row["manual_strict_refusal_rate"] == 1.0
