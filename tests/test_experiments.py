"""Các bản thí nghiệm: lọc thực thể chung chung, tập ứng viên bằng nhau, độ đo trùng từ."""
from types import SimpleNamespace

import pytest

from src import config
from src.evaluation.metrics import answer_overlap, summarize
from src.evaluation.pool_check import check_pools, pool_table
from src.graph.generic import generic_entity_keys
from src.pipelines.base import DOC_CONTEXT_HEADER, GRAPH_CONTEXT_HEADER, build_context
from src.pipelines.factory import build_pipelines, parse_methods
from src.pipelines.graph_rag import GraphRAG
from src.pipelines.graph_rerank import CachedReranker


@pytest.fixture
def pipes(sample_env):
    return build_pipelines("naive,naive12,graph_loc,rerank30,graph30,graph60,graph30_facts", llm=None,
                           embedder=sample_env.embedder, vectorstore=sample_env.vectorstore, store=sample_env.store,
                           communities=sample_env.communities)


def test_loc_tu_chung_giu_ten_rieng():
    chunks = [SimpleNamespace(source=f"{i}.pdf", text="Nghiên cứu này là một nghiên cứu dùng PhoBERT ở Hà Nội; nghiên cứu mới")
              for i in range(4)] + [SimpleNamespace(source="0.pdf", text="lan truyền nhãn")]
    entities = [{"key": n.lower(), "name": n} for n in ("nghiên cứu", "PhoBERT", "Hà Nội", "lan truyền nhãn", "n", "vắng mặt")]
    assert generic_entity_keys(entities, chunks, doc_ratio=0.5) == {"nghiên cứu", "n"}


def test_thuc_the_bi_loai_khong_lam_diem_xuat_phat(sample_env):
    question = "ViT5 và BARTpho dựa trên những mô hình nào?"
    key = next(e["key"] for e in sample_env.store.entity_index() if e["name"] == "ViT5")
    rag = GraphRAG(sample_env.store, vectorstore=sample_env.vectorstore, exclude={key})
    assert rag.query(question, generate=False)["seed_entities"] == ["BARTpho"]


def test_all_khong_gom_ban_thi_nghiem():
    assert parse_methods("all") == list(config.METHODS)
    assert parse_methods("graph30,naive") == ["naive", "graph30"]
    with pytest.raises(ValueError):
        parse_methods("khong_co")


def test_tap_ung_vien_bang_nhau_va_khong_trung(pipes, monkeypatch):
    monkeypatch.setattr(config, "EXPERIMENT_POOL", 6)
    monkeypatch.setattr(config, "EXPERIMENT_GRAPH_CHUNKS", 3)
    question = "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?"
    vector, graph = pipes["rerank30"].pool(question), pipes["graph30"].pool(question)
    ids = [c.id for c in graph["chunks"]]
    assert len(vector["chunks"]) == len(ids) == len(set(ids)) == 6
    assert ids[:3] == [c.id for c in vector["chunks"][:3]]
    assert 0 < len(graph["graph_ids"]) <= 3
    # Không có thực thể nào thì bù đủ bằng vector: trùng hệt bản chỉ dùng vector
    empty = pipes["graph30"].pool("zzz")
    assert empty["seeds"] == [] and [c.id for c in empty["chunks"]] == [c.id for c in pipes["rerank30"].pool("zzz")["chunks"]]


def test_ban_cong_don_giu_du_vector(pipes, monkeypatch):
    monkeypatch.setattr(config, "TOP_K_RETRIEVE", 4)
    monkeypatch.setattr(config, "EXPERIMENT_GRAPH_CHUNKS", 3)
    question = "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?"
    pool = pipes["graph60"].pool(question)
    ids = [c.id for c in pool["chunks"]]
    assert ids[:4] == [c.id for c, _ in pipes["naive"].vectorstore.search(question, k=4)]
    assert ids[4:] == pool["graph_ids"] and 0 < len(ids[4:]) <= 3 and len(set(ids)) == len(ids)


def test_ban_co_quan_he_khong_dai_hon(pipes):
    question = "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?"
    plain, facts = (pipes[k].retrieve(question) for k in ("graph30", "graph30_facts"))
    size = lambda r: sum(len(c.text) for c in r["chunks"]) + sum(map(len, r["facts"]))
    assert facts["facts"] and len(facts["chunks"]) == len(plain["chunks"]) - 1
    assert size(facts) <= size(plain)
    context = build_context(facts["chunks"], facts["facts"], facts_last=True)
    assert context.index(DOC_CONTEXT_HEADER) < context.index(GRAPH_CONTEXT_HEADER)


def test_reranker_nho_diem():
    calls = []
    inner = SimpleNamespace(score=lambda q, texts: calls.append(list(texts)) or [float(len(t)) for t in texts])
    cached = CachedReranker(inner)
    assert cached.score("q", ["a", "bb"]) == [1.0, 2.0] and cached.score("q", ["bb", "ccc"]) == [2.0, 3.0]
    assert calls == [["a", "bb"], ["ccc"]]


def test_do_ung_vien_va_trung_tu(pipes):
    rows = check_pools(pipes, [{"id": "q1", "type": "single-hop", "question": "PhoBERT dựa trên mô hình nào?",
                                "sources": [], "evidence": ["RoBERTa"]}])
    assert rows[0]["pools"]["vector50"]["evidence"] == 1.0 and "Vector 20 + đồ thị 10" in pool_table(rows)
    assert answer_overlap("Đạt F1 [1].", "đạt F1 cao") == (0.8, 0.667)
    assert answer_overlap("", "đáp án") == (0.0, 0.0)
    row = {"question_id": "q1", "method": "GraphRAG", "type": "global", "answer": "a b", "ground_truth": "a b"}
    assert summarize([row])[0]["answer_recall"] == 1.0
