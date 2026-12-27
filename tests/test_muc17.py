"""Kiểm thử script tái lập mục 17, provenance reranker/LLM, READ_ONLY_CACHE, chấm mù trộn & phản ví dụ vòng 3."""
import csv
import json

import pytest

from src import config
from src.cli import main
from src.evaluation.runner import run_questions
from src.pipelines.graph_rag import GraphRAG
from src.pipelines.rerank_rag import RerankRAG
from src.retrieval.reranker import LexicalReranker


def _graph_row(qid, qtype, question, gt, answer="đáp án", search_type="Local", **extra):
    row = {
        "question_id": qid,
        "type": qtype,
        "question": question,
        "ground_truth": gt,
        "method": "GraphRAG",
        "answer": answer,
        "source_hit": 1.0,
        "evidence_hit": None if qtype == "global" else 0.5,
        "search_type": search_type,
        "latency": 19.5,
        "run_id": "run_new_1",
        "llm_provider": "openai",
        "llm_model": "gpt-4o-mini",
        "llm_temperature": 0.1,
        "graph_search_mode": "auto",
        "analyze_prompt_sha256": "bf8ed80bcc915585",
        "m17_prompt_sha256": "8aa5d34af85d4318",
        "embedding_backend": "sentence-transformers", "embedding_model": "BAAI/bge-m3",
        "data_mode": "llm_run",
        "llm_used": True,
    }
    row.update(extra)
    return row


def _write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")
    return path


def test_rerank_rag_ghi_provenance_reranker(sample_env):
    res = RerankRAG(sample_env.vectorstore, LexicalReranker(), llm=None, candidates=5, top_k=2).query(
        "PhoBERT", generate=False
    )
    assert res["reranker_model"] == "lexical"
    assert res["reranker_backend"] == "lexical"


def test_run_questions_ghi_run_meta(sample_env):
    class Stub:
        method = "Naive RAG"

        def query(self, question, generate=True):
            return {"answer": "ok", "contexts": [], "sources": [], "chunks": [], "latency": 0.1, "timings": {}}

    q = {"id": "s1", "question": "A?", "type": "single-hop", "ground_truth": "B", "sources": [], "evidence": []}
    meta = {"run_id": "r1", "llm_model": "gpt-4o-mini", "llm_temperature": 0.1,
            "graph_search_mode": "auto", "analyze_prompt_sha256": "deadbeef"}
    rows = run_questions({"naive": Stub()}, [q], generate=True, progress=False, run_meta=meta)
    assert rows[0]["run_id"] == "r1"
    assert rows[0]["llm_model"] == "gpt-4o-mini"
    assert rows[0]["analyze_prompt_sha256"] == "deadbeef"


def test_read_only_cache_khong_ghi_de_entity_vectors(sample_env, tmp_path, monkeypatch):
    cache_path = tmp_path / "entity_vectors.npz"
    cache_path.write_bytes(b"corrupt-original-sentinel")
    monkeypatch.setattr(config, "ENTITY_VECTORS_FILE", cache_path)
    monkeypatch.setattr(config, "READ_ONLY_CACHE", True)

    rag = GraphRAG(sample_env.store, None, vectorstore=sample_env.vectorstore)
    rag.linker._load()
    keys, vectors = rag.linker._entity_vectors()
    assert len(keys) == len(vectors) and len(keys) > 0
    assert cache_path.read_bytes() == b"corrupt-original-sentinel"


def test_evaluate_bao_loi_khi_thieu_index_hoac_graph(tmp_path):
    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    with pytest.raises(SystemExit, match="Chưa có vector index"):
        main([
            "--data-dir", str(empty_data),
            "--results-dir", str(tmp_path / "out"),
            "evaluate",
            "--questions", str(config.SAMPLE_QUESTIONS),
            "--methods", "graph",
            "--retrieval-only",
        ])

    (empty_data / "index").mkdir()
    (empty_data / "index" / "meta.json").write_text('{"embedding_model":"hash-512"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="Chưa có đồ thị"):
        main([
            "--data-dir", str(empty_data),
            "--results-dir", str(tmp_path / "out"),
            "evaluate",
            "--questions", str(config.SAMPLE_QUESTIONS),
            "--methods", "graph",
            "--retrieval-only",
        ])


def test_exact_historical_corrections(tmp_path):
    from src.evaluation.muc17 import _normalize_baseline
    path = config.PROJECT_ROOT / "results/answers.jsonl"
    if not path.exists():
        pytest.skip("Không đóng gói baseline lịch sử")
    originals = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    questions = json.loads((config.PROJECT_ROOT / "data/eval/questions.json").read_text(encoding="utf-8"))
    current = {q["id"]: dict(q, question_id=q["id"]) for q in questions}
    rows = [dict(r) for r in originals]
    _normalize_baseline(rows, list(current.values()))
    assert [r["question_id"] for r, old in zip(rows, originals) if r != old] == ["s029"] * 3 + ["s034"] * 3
    assert all(r["ground_truth"] == current[r["question_id"]]["ground_truth"] for r in rows)
    for qid in ("s029", "s034", "s001"):
        old = next(r for r in originals if r["question_id"] == qid and r["method"] == "GraphRAG")
        for field in ("question", "ground_truth"):
            with pytest.raises(ValueError):
                _normalize_baseline([dict(old, **{field: old[field] + " "})], [current[qid]])
            with pytest.raises(ValueError):
                _normalize_baseline([dict(old)], [dict(current[qid], **{field: current[qid][field] + " "})])
        if qid != "s001":
            with pytest.raises(ValueError):
                _normalize_baseline([dict(old)], [old])


def test_official_questions_preserve_exact_text(tmp_path):
    from src.evaluation.questions import load_questions, QuestionFileError
    path = tmp_path / "q.json"
    path.write_text(json.dumps([dict(id="s029", type="single-hop", question="Q", ground_truth="A ")]))
    with pytest.raises(QuestionFileError, match="ground_truth"):
        load_questions(path, exact_text=True)
    assert load_questions(path)[0]["ground_truth"] == "A"


def test_three_method_report_and_blind(tmp_path):
    from src.evaluation.muc17 import export_three_methods
    base = config.PROJECT_ROOT / "results/answers.jsonl"
    if not base.exists():
        pytest.skip("Không đóng gói baseline lịch sử")
    qs = json.loads((config.PROJECT_ROOT / "data/eval/questions.json").read_text(encoding="utf-8"))
    graph = _write_jsonl(tmp_path / "graph.jsonl", [
        _graph_row(q["id"], q["type"], q["question"], q["ground_truth"], answer=q["ground_truth"],
                method="GraphRAG", token_f1=0, answer_recall=0) for q in qs
    ])
    blind = tmp_path / "blind"
    report = export_three_methods(base, graph, tmp_path, blind)
    methods = {r["method"]: r for r in report["main_comparison"]}
    assert set(methods) == {"GraphRAG", "Naive RAG", "RAG + Re-ranking"}
    assert methods["GraphRAG"]["token_f1"] == 1
    assert len(report["summary"]) == 12
    with (blind / "cham_tay/cham_ABC.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 300 and all(not r["grade"] and "method" not in r for r in records)
    with pytest.raises(FileExistsError):
        export_three_methods(base, graph, tmp_path, blind)


@pytest.mark.parametrize("field,value", [
    ("llm_provider", "groq"), ("llm_model", "gpt-4o"), ("llm_temperature", 0.9),
    ("graph_search_mode", "global"), ("data_mode", "offline_hash"), ("llm_used", False),
    ("analyze_prompt_sha256", "old"), ("m17_prompt_sha256", "old"), ("m17_prompt_sha256", None),
    ("embedding_backend", "hash"), ("embedding_model", "hash-128"), ("run_id", " "),
])
def test_graph_rejects_wrong_provenance(field, value):
    from src.evaluation.muc17 import validate_official_config
    row = _graph_row("q", "global", "Q", "A")
    if value is None:
        del row[field]
    else:
        row[field] = value
    with pytest.raises(ValueError, match=field):
        validate_official_config(row)


def test_graph_cli_to_comparison_and_blind(tmp_path, monkeypatch):
    from src.evaluation import muc17
    from src.evaluation.grading import merge_blind
    from src.pipelines import factory

    questions = config.PROJECT_ROOT / "data/eval/questions.json"
    qs = json.loads(questions.read_text(encoding="utf8"))
    base = _write_jsonl(tmp_path / "base.jsonl", [
        dict(question_id=q["id"], question=q["question"], type=q["type"], ground_truth=q["ground_truth"],
             method=m, answer="Ví dụ [1, 2] [C34] (C3, C168) (C170)")
        for q in qs for m in muc17.BASELINE_METHODS
    ])
    # Chỉ dùng bộ tổng hợp trong test để không cần đáp án lịch sử trên máy chạy.
    monkeypatch.setattr(muc17, "_CORRECTIONS", {})
    for key, value in dict(LLM_PROVIDER="openai", LLM_MODEL="gpt-4o-mini", LLM_TEMPERATURE=0.1,
                           GRAPH_SEARCH_MODE="auto", EMBEDDING_BACKEND="sentence-transformers").items():
        monkeypatch.setattr(config, key, value)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (config.INDEX_DIR / "meta.json").write_text(json.dumps({"embedding_model": "BAAI/bge-m3"}))
    config.GRAPH_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.GRAPH_FILE.write_text("{}")

    class Graph:
        method = "GraphRAG"

        def query(self, question, generate):
            return dict(answer="Ví dụ [1, 2] [C34] (C3, C168) (C170)", sources=[], contexts=[], chunks=[], search_type="Local")

    monkeypatch.setattr(factory, "build_pipelines", lambda *a, **kw: {"graph": Graph()})
    monkeypatch.setattr("src.cli._need_llm", lambda: None)
    run = tmp_path / "run"
    main(["--results-dir", str(run), "evaluate", "--methods", "graph", "--questions", str(questions)])
    graph = run / "answers.jsonl"
    blind = tmp_path / "blind"
    muc17.main(["export-comparison", "--baseline-answers", str(base), "--graph-answers", str(graph),
                "--blind-out", str(blind), "--out", str(tmp_path / "report")])
    assert (tmp_path / "report/comparison_three.md").exists()
    assert all("[C34]" in p.read_text(encoding="utf8") for p in (base, graph))
    sheet = blind / "cham_tay/cham_ABC.csv"
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 300 and all(r["answer"] == "Ví dụ" for r in records)
    records[0]["grade"] = "đúng"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)
    rows = [json.loads(line) for line in (blind / "answers.jsonl").read_text(encoding="utf8").splitlines()]
    assert not merge_blind(rows, blind)["stale"]
    grades = blind / "manual_grading.csv"
    with pytest.raises(ValueError, match="300"):
        muc17.export_three_methods(base, graph, tmp_path, ai_grades=grades)
    for r in records:
        r["grade"] = "một phần"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)
    merge_blind(rows, blind)
    report = muc17.export_three_methods(base, graph, tmp_path, ai_grades=grades)
    assert all(r["manual_accuracy"] == 0.5 for r in report["summary"])
    md = (tmp_path / "comparison_three.md").read_text(encoding="utf8")
    assert "Điểm AI" in md and "g011" in md and "0.500 = " in md
    grades.write_text(grades.read_text(encoding="utf-8-sig").replace("Ví dụ", "khác", 1), encoding="utf8")
    with pytest.raises(ValueError, match="không khớp"):
        muc17.export_three_methods(base, graph, tmp_path, ai_grades=grades)


def test_g011_blind_cluster_citations_only():
    from src.evaluation.muc17 import _blind_answer
    text = "Học sâu (deep learning) (C3, C168). Forest (C170), SVM (C75). Học sâu (C1, C170)."
    assert _blind_answer(text) == "Học sâu (deep learning). Forest, SVM. Học sâu."
    technical = "F1 (0,91), (CNN, SVM), (C3 là biến), C4.5, (2024), (95%)."
    assert _blind_answer(technical) == technical
