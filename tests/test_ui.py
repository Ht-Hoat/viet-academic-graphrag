"""Hàm phụ của giao diện (src/ui.py) — không cần Streamlit."""
import json

from src.ui import (escape_md, fmt_number, grades_differ, load_answers, metric_rows, question_cases, relation_lines,
                    subgraph_to_dot, timing_text)

SUMMARY = [
    {"method": "Naive RAG", "type": "all", "n": 2, "source_hit": 0.5, "manual_accuracy": 0.25, "latency_mean": 2.0},
    {"method": "GraphRAG", "type": "all", "n": 2, "source_hit": 1.0, "manual_accuracy": 0.75, "latency_mean": 5.0},
    {"method": "Naive RAG", "type": "single-hop", "n": 1, "source_hit": 1.0, "manual_accuracy": 0.5},
]


def test_bang_chi_so_theo_loai_cau_hoi():
    rows = metric_rows(SUMMARY, "all")
    assert [row["Chỉ số"] for row in rows] == ["Chấm tay", "Đúng trang nguồn", "Thời gian TB (giây)"]
    assert rows[0] == {"Chỉ số": "Chấm tay", "Naive RAG": 0.25, "GraphRAG": 0.75}
    # chỉ số không có giá trị (RAGAS chưa chạy) không hiện thành dòng trống
    assert all("Faithfulness" != row["Chỉ số"] for row in rows)
    assert metric_rows(SUMMARY, "single-hop") == [{"Chỉ số": "Chấm tay", "Naive RAG": 0.5},
                                                  {"Chỉ số": "Đúng trang nguồn", "Naive RAG": 1.0}]
    assert metric_rows(SUMMARY, "global") == []


def test_gom_cau_tra_loi_theo_cau_hoi(tmp_path):
    rows = [
        {"question_id": "q1", "type": "single-hop", "question": "Hỏi 1", "ground_truth": "Đáp 1",
         "method": "Naive RAG", "answer": "A", "sources": ["a.pdf — trang 1"], "latency": 1.0,
         "ragas": {"faithfulness": 1}},
        {"question_id": "q1", "type": "single-hop", "question": "Hỏi 1", "ground_truth": "Đáp 1",
         "method": "GraphRAG", "answer": "", "error": "Lỗi API", "search_type": "Local"},
        {"question_id": "q2", "type": "global", "question": "Hỏi 2", "ground_truth": "Đáp 2",
         "method": "Naive RAG", "answer": "B"},
    ]
    path = tmp_path / "answers.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n\n", encoding="utf-8")
    assert load_answers(tmp_path) == rows
    assert load_answers(tmp_path / "khong_co") == []

    cases = question_cases(rows, {("q1", "Naive RAG"): 1.0, ("q1", "GraphRAG"): 0.0, ("q2", "Naive RAG"): 0.5})
    assert [case["id"] for case in cases] == ["q1", "q2"]
    first = cases[0]
    assert first["question"] == "Hỏi 1" and first["ground_truth"] == "Đáp 1"
    assert first["answers"]["Naive RAG"]["grade"] == 1.0
    assert first["answers"]["GraphRAG"]["answer"] == "Lỗi API"  # lỗi vẫn hiện thay vì ô trống
    assert first["answers"]["GraphRAG"]["search_type"] == "Local"
    assert grades_differ(first) and not grades_differ(cases[1])
    assert question_cases(rows)[0]["answers"]["Naive RAG"]["grade"] is None  # chưa chấm


def test_dinh_dang_hien_thi():
    assert fmt_number(2723) == "2.723" and fmt_number(28) == "28"
    assert timing_text({"vector": 0.42, "generate": 2.0}) == "tìm đoạn văn 0.4 s · sinh câu trả lời 2.0 s"
    assert timing_text({"la": 1}) == "la 1.0 s"
    # đoạn trích có ký tự markdown/LaTeX được giữ nguyên văn
    assert escape_md("F1 = 0.9 *đậm* $x$ # tiêu đề") == r"F1 = 0\.9 \*đậm\* \$x\$ \# tiêu đề"


def test_quan_he_va_hinh_do_thi():
    paths = [
        {"nodes": [{"key": "phobert", "name": "PhoBERT", "type": "METHOD"},
                   {"key": "roberta", "name": "RoBERTa", "type": "METHOD"}],
         "rels": [{"source": "phobert", "type": "dựa_trên", "target": "roberta"}]},
        {"nodes": [{"key": "phobert", "name": "PhoBERT", "type": "METHOD"},
                   {"key": "roberta", "name": "RoBERTa", "type": "METHOD"},
                   {"key": "facebook", "name": "Facebook AI", "type": "ORG"}],
         "rels": [{"source": "phobert", "type": "dựa_trên", "target": "roberta"},
                  {"source": "facebook", "type": "phát_triển", "target": "roberta"}]},
    ]
    assert relation_lines(paths) == ["PhoBERT → dựa trên → RoBERTa", "Facebook AI → phát triển → RoBERTa"]

    subgraph = {"nodes": [{"id": "phobert", "label": "PhoBERT", "seed": True},
                          {"id": "bai", "label": "comparison of machine learning algorithms for sentiment analysis "
                                                 "of vietnamese youtube subtitles"}],
                "edges": [{"source": "bai", "target": "phobert", "label": "sử_dụng"}]}
    dot = subgraph_to_dot(subgraph, layout="twopi")
    assert 'layout=twopi' in dot and 'root="phobert"' in dot and "penwidth=3" in dot
    long_label = next(line for line in dot.splitlines() if line.strip().startswith('"bai"'))
    assert "\\n" in long_label and "…" in long_label  # tên dài xuống dòng và bị cắt bớt
    assert "layout=" not in subgraph_to_dot(subgraph)  # mặc định vẫn là dot như cũ


def test_thong_bao_loi_de_hieu():
    from src.ui import friendly_error

    blocked = OSError('[WinError 4551] An Application Control policy has blocked this file. '
                      'Error loading "torch_python.dll"')
    message = friendly_error(blocked)
    assert message.startswith("Windows (Application Control") and "torch_python.dll" in message
    assert friendly_error(ValueError("sai")) == "ValueError: sai"


def test_bo_o_dung_le_khi_ve_cum():
    from src.ui import trim_subgraph

    subgraph = {"nodes": [{"id": "le"}, {"id": "a"}, {"id": "b"}, {"id": "c"}],
                "edges": [{"source": "a", "target": "b", "label": "x"}, {"source": "b", "target": "c", "label": "y"}]}
    assert [n["id"] for n in trim_subgraph(subgraph, 10)["nodes"]] == ["a", "b", "c"]
    small = trim_subgraph(subgraph, 2)
    assert [n["id"] for n in small["nodes"]] == ["a", "b"] and small["edges"] == [subgraph["edges"][0]]
