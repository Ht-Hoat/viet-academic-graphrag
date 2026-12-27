"""Hàm phụ của giao diện (src/ui.py) và kiểm thử AppTest cho app.py."""
import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from src import config
from src.ui import (GRADE_BADGES, escape_answer, escape_md, fmt_number, grades_differ, load_answers,
                    load_experiment_data, metric_rows, question_cases, relation_lines, subgraph_to_dot, timing_text)

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = ROOT / "app.py"
REAL_EXP_DIR = ROOT / "results" / "thi_nghiem"
REAL_OFFLINE_REPORT = ROOT / "results" / "bo_sung_offline" / "bao_cao.json"
REAL_QUESTIONS = ROOT / "data" / "eval" / "questions.json"
_REAL_SLEEP = time.sleep  # conftest.py tắt time.sleep toàn cục khiến vòng chờ GIL của AppTest quay 100% CPU
HAS_REAL_EXP = (
    (REAL_EXP_DIR / "cham_4_nguoi" / "khoa" / "khoa.json").exists()
    and (REAL_EXP_DIR / "summary.json").exists()
    and REAL_QUESTIONS.exists()
)

SUMMARY = [
    {"method": "Naive RAG", "type": "all", "n": 2, "source_hit": 0.5, "manual_accuracy": 0.25, "latency_mean": 2.0},
    {"method": "GraphRAG", "type": "all", "n": 2, "source_hit": 1.0, "manual_accuracy": 0.75, "latency_mean": 5.0},
    {"method": "Naive RAG", "type": "single-hop", "n": 1, "source_hit": 1.0, "manual_accuracy": 0.5},
]


def test_bang_chi_so_theo_loai_cau_hoi():
    rows = metric_rows(SUMMARY, "all")
    assert [row["Chỉ số"] for row in rows] == ["Chấm tay", "Có ít nhất một nguồn", "Thời gian TB (giây)"]
    assert rows[0] == {"Chỉ số": "Chấm tay", "Naive RAG": 0.25, "GraphRAG": 0.75}
    # chỉ số không có giá trị (RAGAS chưa chạy) không hiện thành dòng trống
    assert all("Faithfulness" != row["Chỉ số"] for row in rows)
    assert metric_rows(SUMMARY, "single-hop") == [{"Chỉ số": "Chấm tay", "Naive RAG": 0.5},
                                                  {"Chỉ số": "Có ít nhất một nguồn", "Naive RAG": 1.0}]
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


def test_escape_answer_chan_anh_link_va_giu_trich_dan():
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
    payloads = [
        "PhoBERT dựa trên RoBERTa [1] và [2, 3], cũng như [1][3].",
        "Xem ![tracker](https://evil.example/a.png) theo [1].",
        "Bấm [vào đây](https://evil.example/x) [2].",
        "Lách backslash \\[x](https://evil.example) và \\\\[y](https://evil.example) và \\\\![z](https://evil.example/i.png).",
        "Ref [click][ref]\n\n[ref]: https://evil.example",
        "Numeric link [1](https://evil.example) và \\\\[1](https://evil.example)",
        "Numeric img ![1](https://evil.example/x.png)",
        "Numeric def [1]: https://evil.example",
        "List numeric def:\n- [1]: https://evil.example",
        "Link kép [1][2](https://evil.example)",
        "Nested [[1]](https://evil.example)",
        "HTML <img src='https://evil.example/x.png'> <a href='https://evil.example'>x</a>",
        "Autolink <https://evil.example> và <user@evil.example>",
        "URL trần https://evil.example/x và http://localhost:8000 và www.evil.example [1].",
        "Mail user@evil.example",
    ]
    for raw in payloads:
        escaped = escape_answer(raw)
        tokens = md.parse(escaped)
        token_types = {child.type for tok in tokens if tok.children for child in tok.children}
        assert "image" not in token_types, f"image rendered for {raw!r}"
        assert "link_open" not in token_types, f"link rendered for {raw!r}"
        assert "html_inline" not in token_types, f"html rendered for {raw!r}"
        assert "html_block" not in {tok.type for tok in tokens}, f"html block rendered for {raw!r}"

    # danh sách, chữ đậm, nghiêng và trích dẫn [n] vẫn render đúng
    rich = "Kết quả **PhoBERT** và *RoBERTa*:\n- Ý một [1]\n- Ý hai [2, 3]"
    rich_html = md.render(escape_answer(rich))
    assert "<strong>PhoBERT</strong>" in rich_html
    assert "<em>RoBERTa</em>" in rich_html
    assert "<ul>" in rich_html and "<li>Ý một [1]</li>" in rich_html and "<li>Ý hai [2, 3]</li>" in rich_html

    assert "[1]" in escape_answer("PhoBERT dựa trên RoBERTa [1].")
    assert "[2, 3]" in escape_answer("So sánh [2, 3].")
    assert "[1][3]" in escape_answer("Hai nguồn [1][3].")
    assert "![tracker](" not in escape_answer("![tracker](https://evil.example/a.png) [1]")
    assert "[1](" not in escape_answer("[1](https://evil.example)")
    assert "[1]:" not in escape_answer("[1]: https://evil.example")
    assert "![1]" not in escape_answer("![1]")
    assert "https://" not in escape_answer("https://evil.example/x [1]")
    assert "www." not in escape_answer("www.evil.example")
    assert "evil.example" not in escape_answer("user@evil.example")
    # lách bằng backslash vẫn không thành link
    bypass = escape_answer(r"\\[x](https://evil.example)")
    bypass_tokens = {c.type for t in md.parse(bypass) if t.children for c in t.children}
    assert "link_open" not in bypass_tokens and "https://" not in bypass


def test_question_cases_tu_chunks_va_nhan_diem_trung_binh():
    rows = [
        {"question_id": "s001", "type": "single-hop", "question": "Hỏi", "ground_truth": "Đáp",
         "method": "Naive RAG", "answer": "Trả lời [1]",
         "chunks": [{"id": "c1", "source": "a.pdf", "page": 2}, {"id": "c2", "source": "a.pdf", "page": 2},
                    {"id": "c3", "source": "b.pdf", "page": 5}]},
    ]
    cases = question_cases(rows, {("s001", "Naive RAG"): 0.75})
    assert cases[0]["answers"]["Naive RAG"]["sources"] == ["a.pdf — trang 2", "b.pdf — trang 5"]
    assert 0.75 in GRADE_BADGES and 0.25 in GRADE_BADGES


@pytest.mark.skipif(not HAS_REAL_EXP, reason="Thiếu dữ liệu results/thi_nghiem/")
def test_du_lieu_bo_130_khop_nguon_team_grading():
    from src.evaluation import team_grading
    from src.evaluation.questions import load_questions

    data = load_experiment_data(REAL_EXP_DIR, REAL_QUESTIONS, REAL_OFFLINE_REPORT)
    assert not data["missing_files"] and not data["errors"]

    main_methods = list(config.METHODS.values())
    assert sorted({r["method"] for r in data["summary"]}) == sorted(main_methods)
    assert sorted({r["method"] for r in data["answers"]}) == sorted(main_methods)
    assert not any(r["method"] in config.EXPERIMENTS.values() for r in data["summary"])
    assert not any(bad in {r["method"] for r in data["summary"]} for bad in ("BM25@5", "RRF@5", "Dense@5", "BM25@12", "RRF@12", "Dense@12"))

    # đối chiếu source_recall, all_sources_hit, all_files với bao_cao.json
    if REAL_OFFLINE_REPORT.exists():
        offline = json.loads(REAL_OFFLINE_REPORT.read_text(encoding="utf-8"))
        offline_map = {(r["method"], r["type"]): r for r in offline}
        for row in data["summary"]:
            src = offline_map[(row["method"], row["type"])]
            for key in ("source_recall", "all_sources_hit", "all_files"):
                assert row[key] == pytest.approx(src[key], abs=1e-9)

    # thiếu bao_cao.json thì bỏ qua các dòng đó, không sập
    no_offline = load_experiment_data(REAL_EXP_DIR, REAL_QUESTIONS, REAL_EXP_DIR / "khong_co.json")
    assert not no_offline["errors"] and not no_offline["missing_files"]
    assert all("all_files" not in r for r in no_offline["summary"])

    team_dir = REAL_EXP_DIR / "cham_4_nguoi"
    merged = team_grading.merge_files(team_dir)
    groups = json.loads((team_dir / "khoa" / "nhom_cau.json").read_text(encoding="utf-8"))
    qtypes = {q["id"]: q["type"] for q in load_questions(REAL_QUESTIONS)}
    expected = team_grading.summarize(merged["grades"], groups, qtypes)

    overall = {r["method"]: r["manual_accuracy"] for r in data["summary"] if r["type"] == "all"}
    for method in main_methods:
        assert overall[method] == pytest.approx(expected["table"][method]["all"], abs=1e-9)
    assert f"{overall['Naive RAG']:.3f}" == "0.384"
    assert f"{overall['RAG + Re-ranking']:.3f}" == "0.506"
    assert f"{overall['GraphRAG']:.3f}" == "0.359"

    exp_cmp = team_grading.compare(merged["grades"], expected, "RAG + Re-ranking", "Naive RAG", None)
    got_cmp = next(c for c in data["comparisons"]["all"] if c["a"] == "RAG + Re-ranking" and c["b"] == "Naive RAG")
    assert got_cmp["diff"] == pytest.approx(exp_cmp["diff"], abs=1e-9)
    assert got_cmp["low"] == pytest.approx(exp_cmp["low"], abs=1e-9)
    assert got_cmp["high"] == pytest.approx(exp_cmp["high"], abs=1e-9)
    assert got_cmp["p"] == pytest.approx(exp_cmp["p"], abs=1e-9)


@pytest.mark.skipif(not HAS_REAL_EXP, reason="Thiếu dữ liệu results/thi_nghiem/")
def test_apptest_tab_ket_qua_130_cau(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from src.evaluation import team_grading
    from src.evaluation.questions import load_questions

    st.cache_data.clear()
    monkeypatch.setattr(time, "sleep", _REAL_SLEEP)
    monkeypatch.setattr(config, "RESULTS_DIR", ROOT / "results")
    monkeypatch.setattr(config, "EVAL_QUESTIONS", REAL_QUESTIONS)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert not at.exception

    team_dir = REAL_EXP_DIR / "cham_4_nguoi"
    merged = team_grading.merge_files(team_dir)
    groups = json.loads((team_dir / "khoa" / "nhom_cau.json").read_text(encoding="utf-8"))
    qtypes = {q["id"]: q["type"] for q in load_questions(REAL_QUESTIONS)}
    expected = team_grading.summarize(merged["grades"], groups, qtypes)

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Naive RAG — điểm chấm tay"] == f"{expected['table']['Naive RAG']['all']:.3f}" == "0.384"
    assert metrics["RAG + Re-ranking — điểm chấm tay"] == f"{expected['table']['RAG + Re-ranking']['all']:.3f}" == "0.506"
    assert metrics["GraphRAG — điểm chấm tay"] == f"{expected['table']['GraphRAG']['all']:.3f}" == "0.359"

    # chỉ trình bày 3 phương pháp chính
    main_df = at.dataframe[0].value
    assert list(main_df.columns) == ["Naive RAG", "RAG + Re-ranking", "GraphRAG"]
    assert all(exp_name not in main_df.columns for exp_name in config.EXPERIMENTS.values())
    assert all(b not in main_df.columns for b in ("BM25@5", "BM25@12", "RRF@5", "RRF@12", "Dense@5", "Dense@12"))
    assert main_df.loc["Chấm tay", "Naive RAG"] == pytest.approx(expected["table"]["Naive RAG"]["all"], abs=1e-9)
    assert main_df.loc["Chấm tay", "RAG + Re-ranking"] == pytest.approx(expected["table"]["RAG + Re-ranking"]["all"], abs=1e-9)
    assert main_df.loc["Chấm tay", "GraphRAG"] == pytest.approx(expected["table"]["GraphRAG"]["all"], abs=1e-9)
    if REAL_OFFLINE_REPORT.exists():
        offline = json.loads(REAL_OFFLINE_REPORT.read_text(encoding="utf-8"))
        offline_all = {r["method"]: r for r in offline if r["type"] == "all"}
        for method in ("Naive RAG", "RAG + Re-ranking", "GraphRAG"):
            assert main_df.loc["Tỷ lệ nguồn tìm được", method] == pytest.approx(offline_all[method]["source_recall"], abs=1e-9)
            assert main_df.loc["Đủ mọi nguồn", method] == pytest.approx(offline_all[method]["all_sources_hit"], abs=1e-9)
            assert main_df.loc["Đủ mọi tệp", method] == pytest.approx(offline_all[method]["all_files"], abs=1e-9)
            assert main_df.loc["Có ít nhất một nguồn", method] == pytest.approx(offline_all[method]["source_hit"], abs=1e-9)

    # bảng CI / p
    comp_df = at.dataframe[1].value
    assert {"So sánh", "Chênh lệch", "KTC 95%", "p", "Hơn / thua (câu)"}.issubset(comp_df.columns)
    exp_all = team_grading.compare(merged["grades"], expected, "RAG + Re-ranking", "Naive RAG", None)
    row_all = comp_df.loc[comp_df["So sánh"] == "RAG + Re-ranking − Naive RAG"].iloc[0]
    assert row_all["Chênh lệch"] == f"{exp_all['diff']:+.3f}"
    assert row_all["KTC 95%"] == f"[{exp_all['low']:+.3f}; {exp_all['high']:+.3f}]"
    assert row_all["p"] == f"{exp_all['p']:.4f}"

    # ghi chú xác nhận chấm tay + ghi chú prompt định tuyến cũ của 100 câu cũ
    captions = "\n".join(c.value for c in at.caption)
    assert "chủ dự án xác nhận chấm tay, không dùng AI" in captions
    assert "prompt định tuyến cũ" in captions and "100 câu cũ" in captions

    # chuyển sang multi-hop cập nhật cả bảng điểm lẫn bảng CI/p
    at.segmented_control(key="eval_type").set_value("multi-hop").run()
    assert not at.exception
    if REAL_OFFLINE_REPORT.exists():
        offline_mh = {r["method"]: r for r in offline if r["type"] == "multi-hop"}
        mh_main = at.dataframe[0].value
        for method in ("Naive RAG", "RAG + Re-ranking", "GraphRAG"):
            assert mh_main.loc["Đủ mọi nguồn", method] == pytest.approx(offline_mh[method]["all_sources_hit"], abs=1e-9)
            assert mh_main.loc["Đủ mọi tệp", method] == pytest.approx(offline_mh[method]["all_files"], abs=1e-9)
    mh_df = at.dataframe[1].value
    exp_mh = team_grading.compare(merged["grades"], expected, "RAG + Re-ranking", "Naive RAG", "multi-hop")
    row_mh = mh_df.loc[mh_df["So sánh"] == "RAG + Re-ranking − Naive RAG"].iloc[0]
    assert row_mh["Chênh lệch"] == f"{exp_mh['diff']:+.3f}"
    assert row_mh["p"] == f"{exp_mh['p']:.4f}"


def test_apptest_thieu_tep_khong_sap(tmp_path, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_data.clear()
    monkeypatch.setattr(time, "sleep", _REAL_SLEEP)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert not at.exception
    info_text = "\n".join(i.value for i in at.info)
    assert "Thiếu tệp kết quả bộ 130 câu" in info_text
    assert "thi_nghiem/summary.json" in info_text
    # không rơi về điểm AI bộ 100 câu cũ
    metric_values = {m.value for m in at.metric}
    assert not ({"0.450", "0.570", "0.435"} & metric_values)

    # trường hợp chỉ có summary.json, thiếu cham_4_nguoi/
    exp_dir = tmp_path / "thi_nghiem"
    exp_dir.mkdir()
    (exp_dir / "summary.json").write_text(json.dumps([
        {"method": "Naive RAG", "type": "all", "n": 130, "source_hit": 0.768, "manual_accuracy": None},
        {"method": "RAG + Re-ranking", "type": "all", "n": 130, "source_hit": 0.888, "manual_accuracy": None},
        {"method": "GraphRAG", "type": "all", "n": 130, "source_hit": 0.832, "manual_accuracy": None},
    ], ensure_ascii=False), encoding="utf-8")
    st.cache_data.clear()
    at2 = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert not at2.exception
    assert any("cham_4_nguoi" in w.value for w in at2.warning)
    assert len(at2.dataframe) >= 1
    assert list(at2.dataframe[0].value.columns) == ["Naive RAG", "RAG + Re-ranking", "GraphRAG"]


def test_apptest_p3_02_escape_cau_tra_loi_llm(monkeypatch):
    import streamlit as st
    from markdown_it import MarkdownIt
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(time, "sleep", _REAL_SLEEP)

    md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])

    def assert_safe(text: str):
        tokens = md.parse(text)
        token_types = {child.type for tok in tokens if tok.children for child in tok.children}
        assert "image" not in token_types
        assert "link_open" not in token_types
        assert "html_inline" not in token_types
        assert "html_block" not in {tok.type for tok in tokens}
        assert "[1]" in text and "[2]" in text
        assert "![ảnh](" not in text and "[link](" not in text
        assert "https://" not in text and r"\<img" in text

    evil_answer = (
        "**PhoBERT** dựa trên *RoBERTa* [1]:\n- Xem ![ảnh](https://evil.example/x.png)\n"
        "- Bấm [link](https://evil.example) hoặc \\[lách](https://evil.example)\n"
        "- HTML <img src=x onerror=alert(1)> và https://evil.example/raw [2]."
    )
    fake_exp = {
        "dir": REAL_EXP_DIR,
        "summary": [
            {"method": "Naive RAG", "type": "all", "n": 1, "source_hit": 1.0, "manual_accuracy": 1.0},
            {"method": "RAG + Re-ranking", "type": "all", "n": 1, "source_hit": 1.0, "manual_accuracy": 1.0},
            {"method": "GraphRAG", "type": "all", "n": 1, "source_hit": 1.0, "manual_accuracy": 0.0},
        ],
        "answers": [
            {"question_id": "q1", "type": "single-hop", "question": "Hỏi?", "ground_truth": "Đáp.",
             "method": "Naive RAG", "answer": evil_answer, "chunks": [{"source": "a.pdf", "page": 1}]},
        ],
        "grades": {("q1", "Naive RAG"): 1.0},
        "grading_meta": None,
        "comparisons": {},
        "missing_files": [],
        "errors": [],
    }

    class FakePipeline:
        def query(self, question, generate=True):
            return {
                "method": "Naive RAG",
                "answer": evil_answer,
                "sources": ["a.pdf — trang 1"],
                "chunks": [{"source": "a.pdf", "page": 1}],
                "contexts": ["Đoạn văn mẫu"],
                "latency": 0.1,
                "timings": {"vector": 0.1},
            }

    st.cache_data.clear()
    st.cache_resource.clear()
    with (patch("src.ui.load_experiment_data", return_value=fake_exp),
          patch("src.ui.status", return_value={
              "chunks": True, "index": True, "graph": False, "communities": False, "llm": True, "llm_name": "fake"
          }),
          patch("src.pipelines.factory.build_pipelines", return_value={"naive": FakePipeline()})):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        assert not at.exception
        # kiểm tra phần xem từng câu (eval_tab)
        eval_md = [m.value for m in at.markdown if "RoBERTa" in m.value]
        assert len(eval_md) == 1
        assert_safe(eval_md[0])
        assert "**PhoBERT**" in eval_md[0] and "*RoBERTa*" in eval_md[0] and "\n- Xem " in eval_md[0]

        # kiểm tra khung kết quả hỏi đáp trực tiếp (ask_tab -> show_result)
        at.text_area(key="question").set_value("PhoBERT dựa trên gì?").run()
        at.pills(key="methods").set_value(["naive"]).run()
        ask_btn = next(b for b in at.button if b.label == "Hỏi")
        ask_btn.click().run()
        assert not at.exception
        all_md = [m.value for m in at.markdown if "RoBERTa" in m.value]
        assert len(all_md) == 2
        for text in all_md:
            assert_safe(text)
            assert "**PhoBERT**" in text and "*RoBERTa*" in text and "\n- Xem " in text
