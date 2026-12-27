"""Bộ câu hỏi, độ đo truy hồi, bảng tổng hợp, chấm tay và chạy đánh giá."""
import json

import pytest

from src import config
from src.evaluation.metrics import evidence_hit, source_hit, summarize, to_markdown
from src.evaluation.questions import QuestionFileError, describe, load_questions, parse_source
from src.evaluation.grading import export_manual_grading, load_grades
from src.evaluation.runner import load_rows, run_questions, save_rows, write_summary
from src.pipelines.factory import build_pipelines, parse_methods


def _write(tmp_path, items):
    path = tmp_path / "q.json"
    path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return path


def test_bo_cau_hoi_mau_hop_le():
    questions = load_questions(config.SAMPLE_QUESTIONS)
    stats = describe(questions)
    assert stats["total"] == 15 and stats["multi-hop"] == 6 and stats["global"] == 2
    assert questions[0]["sources"] == [("01_transformer_bert_roberta.txt", None)]


def test_bo_cau_hoi_loi_bao_du_cac_cho_sai(tmp_path):
    path = _write(tmp_path, [{"question": "A?", "type": "khó", "ground_truth": "x"},
                             {"question": "", "type": "global"},
                             {"id": "q1", "question": "B?", "type": "global"},
                             {"id": "q1", "question": "C?", "type": "global", "ground_truth": "y"}])
    with pytest.raises(QuestionFileError) as error:
        load_questions(path)
    message = str(error.value)
    assert "'type'" in message and "thiếu 'question'" in message and "thiếu 'ground_truth'" in message
    assert "trùng id 'q1'" in message
    with pytest.raises(FileNotFoundError):
        load_questions(tmp_path / "khong-co.json")


def test_parse_source():
    assert parse_source("data/pdfs/a.pdf#3") == ("a.pdf", 3)
    assert parse_source("a.pdf") == ("a.pdf", None)
    assert parse_source({"source": "a.pdf", "page": 2}) == ("a.pdf", 2)


def test_source_hit_va_evidence_hit():
    result = {"chunks": [{"source": "a.pdf", "page": 3}], "contexts": ["PhoBERT dựa trên RoBERTa"],
              "sources": ["a.pdf — trang 3"]}
    assert source_hit(result, [("a.pdf", 3)]) == 1.0
    assert source_hit(result, [("a.pdf", 4)]) == 0.0
    assert source_hit(result, [("b.pdf", None), ("a.pdf", None)]) == 1.0
    assert source_hit(result, []) is None
    assert source_hit({"chunks": [], "sources": ["Cụm C0", "b.pdf — trang 1"]}, [("b.pdf", None)]) == 1.0
    assert evidence_hit(result, ["RoBERTa", "Facebook AI"]) == 0.5
    assert evidence_hit(result, []) is None


def test_summarize_theo_phuong_phap_va_loai_cau():
    rows = [
        {"question_id": "q1", "method": "Naive RAG", "type": "single-hop", "latency": 1.0, "source_hit": 1.0,
         "ragas": {"faithfulness": 0.8}},
        {"question_id": "q2", "method": "Naive RAG", "type": "multi-hop", "latency": 3.0, "source_hit": 0.0,
         "ragas": {"faithfulness": 0.4}},
        {"question_id": "q2", "method": "GraphRAG", "type": "multi-hop", "error": "lỗi"},
    ]
    summary = summarize(rows, grades={("q1", "Naive RAG"): 1.0, ("q2", "Naive RAG"): 0.5})
    by_key = {(r["method"], r["type"]): r for r in summary}
    overall = by_key[("Naive RAG", "all")]
    assert overall["n"] == 2 and overall["latency_mean"] == 2.0 and overall["source_hit"] == 0.5
    assert overall["faithfulness"] == 0.6 and overall["manual_accuracy"] == 0.75
    assert by_key[("GraphRAG", "multi-hop")]["errors"] == 1
    assert [r["method"] for r in summary][:3] == ["Naive RAG"] * 3  # Naive RAG đứng trước GraphRAG
    table = to_markdown(summary)
    assert "Faithfulness" in table and "Chấm tay" in table and "Ctx Recall" not in table


def test_cham_tay_xuat_va_doc_lai(tmp_path):
    rows = [{"question_id": "q1", "type": "single-hop", "method": "Naive RAG", "question": "A?",
             "ground_truth": "x", "answer": "y"}]
    path = export_manual_grading(rows, tmp_path)
    content = path.read_text(encoding="utf-8-sig").splitlines()
    content[1] = content[1].replace(",y,,", ",y,một phần,")
    path.write_text("\n".join(content), encoding="utf-8-sig")
    assert load_grades(path) == {("q1", "Naive RAG"): 0.5}
    export_manual_grading(rows, tmp_path)  # xuất lại không mất điểm đã chấm
    assert load_grades(path) == {("q1", "Naive RAG"): 0.5}


def test_parse_methods():
    assert parse_methods("all") == ["naive", "rerank", "graph"]
    assert parse_methods("graph, naive") == ["naive", "graph"]
    with pytest.raises(ValueError):
        parse_methods("bm25")


def test_chay_bo_cau_hoi_mau_tren_ca_ba_pipeline(sample_env):
    pipelines = build_pipelines("all", llm=None, vectorstore=sample_env.vectorstore, store=sample_env.store,
                                communities=sample_env.communities)
    questions = load_questions(config.SAMPLE_QUESTIONS)
    rows = run_questions(pipelines, questions, generate=False, progress=False)
    assert len(rows) == 45 and not [r for r in rows if r.get("error")]
    graph_rows = [r for r in rows if r["method_key"] == "graph"]
    assert {r["search_type"] for r in graph_rows if r["type"] == "global"} == {"Global"}
    save_rows(rows)
    assert load_rows() == json.loads(json.dumps(rows, default=str))
    summary = write_summary(rows)
    assert (config.RESULTS_DIR / "summary.md").exists() and len(summary) == 12


def test_cau_loi_khong_lam_dung_ca_luot(sample_env):
    class Broken:
        method = "Hỏng"

        def query(self, question, generate=True):
            raise RuntimeError("API sập")

    rows = run_questions({"broken": Broken()}, load_questions(config.SAMPLE_QUESTIONS)[:2], progress=False)
    assert [r["error"] for r in rows] == ["RuntimeError: API sập"] * 2


def test_va_module_vertexai_da_bi_bo(monkeypatch):
    import builtins
    import sys

    from src.evaluation import ragas_eval

    name = "langchain_community.chat_models.vertexai"
    real_import = builtins.__import__

    def import_without_vertexai(module, *args, **kwargs):  # giả lập langchain-community bản mới đã bỏ module
        if module == name:
            raise ImportError(module)
        return real_import(module, *args, **kwargs)

    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(builtins, "__import__", import_without_vertexai)
    ragas_eval._patch_removed_vertexai()
    assert isinstance(sys.modules[name].ChatVertexAI, type)


def test_embedding_dua_cho_ragas_co_ten_model_dang_chuoi():
    pytest.importorskip("ragas")
    from ragas.embeddings import LangchainEmbeddingsWrapper

    from src.evaluation.ragas_eval import _named_embeddings
    from src.retrieval.embeddings import HashEmbeddings

    class WithModelObject(HashEmbeddings):
        model = object()  # như SentenceTransformerEmbeddings: .model là đối tượng model, không phải tên

    embedder = WithModelObject()
    wrapped = LangchainEmbeddingsWrapper(_named_embeddings(embedder))
    assert wrapped.embed_query("PhoBERT") == embedder.embed_query("PhoBERT")
    assert wrapped.embed_documents(["a", "b"]) == embedder.embed_documents(["a", "b"])


def test_import_duoc_ragas_sau_khi_va():
    pytest.importorskip("ragas")
    from src.evaluation.ragas_eval import _metrics

    assert set(_metrics()) == {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}


def test_two_sources():
    from src.evaluation.metrics import source_metrics

    refs = [("a", 2), ("b", None)]
    chunks = [{"source": "a", "page": 1}, {"source": "b", "page": 4}]
    partial = source_metrics({"chunks": chunks}, refs)
    assert partial == dict(source_hit=1, source_recall=0.5, all_sources_hit=0)
    chunks.append({"source": "a", "page": 2})
    full = source_metrics({"chunks": chunks}, refs)
    assert full == dict(source_hit=1, source_recall=1, all_sources_hit=1)
    summary = summarize([dict(method="M", question_id=i, **s) for i, s in enumerate([partial, full])])
    assert summary[0]["source_recall"] == 0.75 and summary[0]["all_sources_hit"] == 0.5
    assert "Có ít nhất một nguồn" in to_markdown(summary)


def test_tokenize_vi_syllables_va_token_f1():
    import unicodedata
    from src.evaluation.metrics import answer_recall, spearman_correlation, token_f1, token_f1_scores, tokenize_vi_syllables

    # Chuẩn hoá NFC/NFD, hạ chữ thường, bỏ nhãn trích dẫn [1][2], [1, 3], [C12], dấu câu và "_"
    nfd = unicodedata.normalize("NFD", "PhoBERT dựa trên RoBERTa [1][2], và lãi_suất [C12] (2024).")
    assert tokenize_vi_syllables(nfd) == ["phobert", "dựa", "trên", "roberta", "và", "lãi", "suất", "2024"]
    assert tokenize_vi_syllables("a [1, 3] b [1-3] c") == ["a", "b", "c"]

    # Khớp tuyệt đối sau chuẩn hoá & bỏ trích dẫn
    assert token_f1("PhoBERT dựa trên RoBERTa [1].", "phobert dựa trên roberta") == pytest.approx(1.0)
    assert answer_recall("PhoBERT dựa trên RoBERTa [1].", "phobert dựa trên roberta") == pytest.approx(1.0)

    # Câu trả lời dài chứa đủ đáp án: Recall = 1.0, Precision < 1.0, F1 = 2PR/(P+R)
    scores = token_f1_scores("Mô hình PhoBERT dựa trên kiến trúc RoBERTa của Facebook AI [1][2].",
                             "PhoBERT dựa trên RoBERTa")
    # pred: 11 tokens (mô hình phobert dựa trên kiến trúc roberta của facebook ai ...), gold: 4 tokens
    assert scores["token_recall"] == pytest.approx(1.0)
    assert scores["token_precision"] == pytest.approx(4 / 11)
    assert scores["token_f1"] == pytest.approx(2 * (4 / 11) * 1.0 / (4 / 11 + 1.0))

    # Multiset: lặp lại từ trong pred không vượt quá số lần trong gold
    rep = token_f1_scores("phobert phobert phobert", "phobert roberta")
    assert rep["token_precision"] == pytest.approx(1 / 3)
    assert rep["token_recall"] == pytest.approx(1 / 2)
    assert rep["token_f1"] == pytest.approx(2 * (1 / 3) * (1 / 2) / (1 / 3 + 1 / 2))

    # Không giao nhau
    zero = token_f1_scores("một hai", "ba bốn")
    assert zero == {"token_precision": 0.0, "token_recall": 0.0, "token_f1": 0.0}

    # Câu chưa sinh (rỗng / None) hoặc thiếu đáp án chuẩn → trả None (không gán 0.0)
    assert token_f1_scores("", "PhoBERT") is None
    assert token_f1_scores("   ", "PhoBERT") is None
    assert token_f1_scores(None, "PhoBERT") is None
    assert token_f1_scores("PhoBERT", "") is None
    assert token_f1_scores("[1][2]", "PhoBERT") == {"token_precision": 0.0, "token_recall": 0.0, "token_f1": 0.0}

    # Spearman correlation có đồng hạng (tie) khớp scipy.stats.spearmanr
    xs = [1.0, 2.0, 2.0, 4.0]
    ys = [10.0, 20.0, 30.0, 40.0]
    rho = spearman_correlation(xs, ys)
    assert rho is not None and 0.9 < rho < 1.0
    scipy_stats = pytest.importorskip("scipy.stats")
    assert rho == pytest.approx(scipy_stats.spearmanr(xs, ys).statistic, abs=1e-9)
    assert spearman_correlation([1.0, 1.0], [2.0, 3.0]) is None
    assert spearman_correlation([1.0], [2.0]) is None


def test_summarize_tinh_token_f1_va_bo_qua_cau_chua_sinh():
    rows = [
        {"question_id": "q1", "method": "Naive RAG", "type": "single-hop",
         "ground_truth": "PhoBERT dựa trên RoBERTa", "answer": "PhoBERT dựa trên RoBERTa [1]."},
        {"question_id": "q2", "method": "Naive RAG", "type": "single-hop",
         "ground_truth": "VinAI Research", "answer": ""},  # chưa sinh → không tính vào trung bình
    ]
    summary = summarize(rows)
    row = next(r for r in summary if r["type"] == "all")
    assert row["token_f1"] == 1.0
    assert row["answer_recall"] == 1.0
    md = to_markdown(summary)
    assert "Token-F1" in md and "Recall đáp án" in md
