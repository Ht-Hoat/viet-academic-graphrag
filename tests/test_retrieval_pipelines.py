"""Embedding, vector index, re-ranking và hai pipeline Naive RAG / RAG + Re-ranking."""
import numpy as np
import pytest

from src.data.chunker import Chunk
from src.llm import LLMNotConfigured
from src.pipelines.base import NOT_FOUND, build_context
from src.pipelines.naive_rag import NaiveRAG
from src.pipelines.rerank_rag import RerankRAG
from src.retrieval.embeddings import HashEmbeddings, get_embeddings
from src.retrieval.reranker import LexicalReranker, get_reranker
from src.retrieval.vectorstore import VectorStore
from tests.fakes import FakeLLM

CHUNKS = [
    Chunk("c1", "PhoBERT là mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt do VinAI Research công bố.", "a.pdf", 1),
    Chunk("c2", "VnCoreNLP là bộ công cụ tách từ và gán nhãn từ loại tiếng Việt.", "b.pdf", 2),
    Chunk("c3", "ROUGE là độ đo dùng cho bài toán tóm tắt văn bản.", "c.pdf", 1),
]


@pytest.fixture
def store():
    return VectorStore.build(CHUNKS, HashEmbeddings(), progress=False)


def test_hash_embeddings_tat_dinh_va_chuan_hoa():
    embedder = HashEmbeddings()
    a, b = embedder.embed_query("PhoBERT tiếng Việt"), HashEmbeddings().embed_query("PhoBERT tiếng Việt")
    assert a == b and np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    assert get_embeddings("hash").model_name == "hash-512"
    with pytest.raises(ValueError):
        get_embeddings("khong-co")


def test_vector_search_xep_dung_chunk_lien_quan(store):
    hits = store.search("bộ công cụ tách từ tiếng Việt", k=2)
    assert hits[0][0].id == "c2" and hits[0][1] >= hits[1][1]
    assert len(store.search("x", k=10)) == 3  # k lớn hơn số chunk


def test_luu_va_nap_index(store, tmp_path):
    store.save(tmp_path / "index")
    loaded = VectorStore.load(HashEmbeddings(), tmp_path / "index")
    assert [c.id for c in loaded.chunks] == ["c1", "c2", "c3"]
    assert loaded.search("độ đo ROUGE", k=1)[0][0].id == "c3"
    with pytest.raises(ValueError, match="hash-64"):
        VectorStore.load(HashEmbeddings(dim=64), tmp_path / "index")
    with pytest.raises(FileNotFoundError):
        VectorStore.load(HashEmbeddings(), tmp_path / "khong-co")


def test_lexical_reranker():
    scores = LexicalReranker().score("độ đo tóm tắt văn bản", [c.text for c in CHUNKS])
    assert scores.index(max(scores)) == 2
    assert get_reranker("lexical").name == "lexical"


def test_default_retrieval_limits():
    from src import config

    chunks = [Chunk(str(i), f"PhoBERT {i}", "a.pdf", i) for i in range(60)]
    store = VectorStore.build(chunks, HashEmbeddings(), progress=False)
    result = NaiveRAG(store).query("PhoBERT", generate=False)
    assert len(result["chunks"]) == result["naive_top_k"] == 30
    rerank = RerankRAG(store, LexicalReranker())
    assert rerank.candidates == 50
    assert len(rerank.retrieve("PhoBERT")["chunks"]) == 5
    assert config.TOP_K_FINAL == config.GLOBAL_TOP_COMMUNITIES == 5


@pytest.mark.parametrize("k", [5, 30])
def test_ooc_records_naive_limit(sample_env, k):
    from src.evaluation.refusal import run_out_of_corpus

    pipeline = NaiveRAG(sample_env.vectorstore, top_k=k)
    question = dict(id="o1", question="PhoBERT?", category="near-topic", ground_truth="")
    rows = run_out_of_corpus({"naive": pipeline}, [question], generate=False)
    assert rows[0]["naive_top_k"] == k


@pytest.mark.parametrize("name", ["answers.jsonl", "summary.json", "summary.md"])
def test_evaluate_preserves_history(tmp_path, monkeypatch, name):
    from argparse import Namespace
    from src import cli, config

    target = tmp_path / "results"
    target.mkdir()
    (target / name).write_bytes(b"history")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", target)
    with pytest.raises(SystemExit, match="--results-dir"):
        cli.cmd_evaluate(Namespace(methods="naive", retrieval_only=True))
    assert (target / name).read_bytes() == b"history"


def test_build_context_danh_so_va_ghi_nguon():
    context = build_context(CHUNKS[:2], facts=["PhoBERT --(sử dụng)--> RoBERTa"])
    assert "PhoBERT --(sử dụng)--> RoBERTa" in context
    assert "[1] Nguồn: a.pdf — trang 1" in context and "[2] Nguồn: b.pdf — trang 2" in context
    assert build_context([]) == "(Không tìm thấy ngữ cảnh liên quan)"


def test_naive_rag_sinh_cau_tra_loi_dung_dinh_dang(store):
    llm = FakeLLM(default="PhoBERT do VinAI Research công bố [1].")
    result = NaiveRAG(store, llm, top_k=2).query("Ai công bố PhoBERT?")
    assert result["method"] == "Naive RAG" and result["answer"].startswith("PhoBERT")
    assert result["chunks"][0]["id"] == "c1" and len(result["contexts"]) == 2
    assert result["sources"][0] == "a.pdf — trang 1"
    assert set(result["timings"]) == {"vector", "generate"} and result["latency"] >= 0
    prompt = llm.calls[0]
    assert "Ai công bố PhoBERT?" in prompt and NOT_FOUND in prompt and "VinAI Research" in prompt


def test_chi_truy_hoi_thi_khong_goi_llm(store):
    llm = FakeLLM()
    result = NaiveRAG(store, llm).query("PhoBERT", generate=False)
    assert result["answer"] == "" and llm.calls == []
    with pytest.raises(LLMNotConfigured):
        NaiveRAG(store, llm=None).query("PhoBERT")


def test_rerank_rag_xep_lai_va_ghi_vi_tri_ban_dau(store):
    class Reverse:
        def score(self, query, texts):  # chấm ngược thứ tự vector search
            return list(range(len(texts)))

    result = RerankRAG(store, Reverse(), llm=None, candidates=3, top_k=2).query("PhoBERT", generate=False)
    vector_order = [c.id for c in store.similarity_search("PhoBERT", k=3)]
    assert [c["id"] for c in result["chunks"]] == vector_order[::-1][:2]
    assert result["initial_ranks"] == [3, 2] and result["candidates"] == 3
    assert set(result["timings"]) == {"vector", "rerank"}
