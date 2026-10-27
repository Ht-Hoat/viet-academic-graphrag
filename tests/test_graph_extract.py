"""Dựng đồ thị offline: chuẩn hoá output LLM, gộp thực thể/quan hệ, cache trích xuất, chia cụm."""
import json

from src import config
from src.data.chunker import Chunk
from src.graph.communities import build_communities, detect_communities, load_communities
from src.graph.extract import (ExtractionCache, aggregate, build_knowledge_graph, clean_extraction, clean_name,
                               entity_key, estimate_extraction, extract_units, group_chunks, normalize_relation,
                               normalize_type, unit_id_for)
from src.graph.memory_store import InMemoryGraphStore
from tests.fakes import FakeLLM

UNIT = [Chunk("c1", "PhoBERT do VinAI Research phát triển.", "a.pdf", 1),
        Chunk("c2", "PhoBERT dựa trên RoBERTa.", "a.pdf", 2)]


def test_clean_name_va_entity_key():
    assert clean_name("  mô hình   PhoBERT ") == "PhoBERT"
    assert clean_name("phương pháp mô hình PhoBERT") == "PhoBERT"
    assert clean_name('"VnCoreNLP".') == "VnCoreNLP"
    assert clean_name("mô hình ngôn ngữ") == "mô hình ngôn ngữ"  # phần sau không phải tên riêng → giữ nguyên
    assert clean_name(None) == ""
    assert entity_key("Mô hình PhoBERT") == entity_key("phobert") == "phobert"


def test_normalize_type_va_relation():
    assert normalize_type("ORGANIZATION") == "ORG"
    assert normalize_type("library") == "TOOL"
    assert normalize_type("không rõ") == "CONCEPT"
    assert normalize_relation("dựa trên") == ("sử_dụng", False)
    assert normalize_relation("được phát triển bởi") == ("đề_xuất", True)
    assert normalize_relation("quan hệ lạ") == ("liên_quan_đến", False)


def test_clean_extraction_nhan_ca_mang_gon_va_object():
    raw = {"entities": [["PhoBERT", "MODEL"], {"name": "VinAI Research", "type": "ORG"}, "rác", ["", "ORG"]],
           "relations": [["PhoBERT", "được_phát_triển_bởi", "VinAI Research"],
                         {"source": "PhoBERT", "relation": "dựa_trên", "target": "RoBERTa"},
                         ["PhoBERT", "sử_dụng", "PhoBERT"], ["chỉ hai phần tử", "x"]]}
    data = clean_extraction(raw)
    assert {e["name"]: e["type"] for e in data["entities"]} == {"PhoBERT": "METHOD", "VinAI Research": "ORG",
                                                                 "RoBERTa": "CONCEPT"}
    assert data["relations"] == [{"source": "VinAI Research", "relation": "đề_xuất", "target": "PhoBERT"},
                                 {"source": "PhoBERT", "relation": "sử_dụng", "target": "RoBERTa"}]
    assert data["dropped_relations"] == 2
    assert clean_extraction("không phải dict")["entities"] == []


def test_aggregate_gop_thuc_the_va_gan_dung_chunk_nguon():
    raw = {"entities": [["PhoBERT", "METHOD"], ["mô hình PhoBERT", "METHOD"], ["VinAI Research", "ORG"],
                        ["RoBERTa", "METHOD"]],
           "relations": [["VinAI Research", "đề_xuất", "PhoBERT"], ["PhoBERT", "sử_dụng", "RoBERTa"]]}
    graph = aggregate([(UNIT, raw), ([Chunk("c3", "x", "b.pdf", 1)], {"error": "invalid_json"})])
    entities = {e["key"]: e for e in graph["entities"]}
    assert set(entities) == {"phobert", "vinai research", "roberta"}
    assert entities["phobert"]["chunk_ids"] == ["c1", "c2"] and entities["roberta"]["chunk_ids"] == ["c2"]
    relations = {(r["source"], r["type"], r["target"]): r for r in graph["relations"]}
    assert relations[("phobert", "sử_dụng", "roberta")]["chunk_ids"] == ["c2"]
    assert graph["stats"]["failed_units"] == 1 and graph["stats"]["chunks"] == 3


def test_group_chunks_theo_file_va_ngan_sach():
    chunks = [Chunk(f"a{i}", "x" * 600, "a.pdf", i) for i in range(3)] + [Chunk("b0", "y" * 100, "b.pdf", 1)]
    assert [[c.id for c in unit] for unit in group_chunks(chunks, max_chars=1500)] == [["a0", "a1"], ["a2"], ["b0"]]


def test_extract_units_dung_cache_khong_goi_lai_llm(tmp_path):
    llm = FakeLLM(default='Kết quả: {"entities": [["PhoBERT", "METHOD"]], "relations": []} xong')
    cache_path = tmp_path / "cache.jsonl"
    first = extract_units([UNIT], llm, ExtractionCache(cache_path), "m", progress=False)
    assert first[0][1]["entities"] == [["PhoBERT", "METHOD"]] and len(llm.calls) == 1
    second = extract_units([UNIT], llm, ExtractionCache(cache_path), "m", progress=False)
    assert second[0][1] == first[0][1] and len(llm.calls) == 1
    # Đổi model → khoá cache khác → trích xuất lại
    extract_units([UNIT], llm, ExtractionCache(cache_path), "model-khac", progress=False)
    assert len(llm.calls) == 2 and unit_id_for(UNIT, "m") != unit_id_for(UNIT, "model-khac")


def test_output_khong_phai_json_duoc_cache_loi_con_loi_mang_thi_khong(tmp_path):
    cache = ExtractionCache(tmp_path / "c.jsonl")
    results = extract_units([UNIT], FakeLLM(default="xin lỗi, tôi không thể"), cache, "m", progress=False)
    assert results[0][1] == {"error": "invalid_json"} and len(cache) == 1
    cache2 = ExtractionCache(tmp_path / "c2.jsonl")
    results = extract_units([UNIT], FakeLLM(fail_times=99), cache2, "m", progress=False)
    assert results[0][1] is None and len(cache2) == 0


def test_cache_bo_qua_dong_ghi_do(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"unit_id": "u1", "chunk_ids": [], "result": {"entities": []}}\n{"unit_id": "u2", "chu',
                    encoding="utf-8")
    assert list(ExtractionCache(path).items) == ["u1"]


def test_estimate_extraction():
    estimate = estimate_extraction(UNIT)
    assert estimate["units"] == estimate["llm_calls"] == 1
    assert estimate["approx_total_tokens"] > estimate["approx_output_tokens"] > 0


def test_build_knowledge_graph_voi_llm_gia():
    llm = FakeLLM(default=json.dumps({"entities": [["PhoBERT", "METHOD"], ["RoBERTa", "METHOD"]],
                                      "relations": [["PhoBERT", "dựa_trên", "RoBERTa"]]}))
    store = InMemoryGraphStore()
    stats = build_knowledge_graph(UNIT, store, llm, progress=False)
    assert stats["entities"] == 2 and stats["relations"] == 1 and store.stats()["relations"] == 1
    assert config.EXTRACTION_CACHE.exists()
    assert "PhoBERT do VinAI Research phát triển." in llm.calls[0]


def test_detect_communities_tach_hai_cum_va_bo_cum_nho():
    keys = ["a", "b", "c", "x", "y", "z", "le"]
    edges = [("a", "b", 1), ("b", "c", 1), ("a", "c", 1), ("x", "y", 1), ("y", "z", 1), ("x", "z", 1)]
    assignment = detect_communities(keys, edges, min_size=3)
    assert "le" not in assignment
    assert assignment["a"] == assignment["b"] == assignment["c"] != assignment["x"] == assignment["y"]
    assert detect_communities([], []) == {}


def test_tom_tat_cum_du_phong_roi_tao_lai_bang_llm(sample_env):
    assert sample_env.communities and all(c["generated_by"] == "fallback" for c in sample_env.communities)
    assert load_communities() == sample_env.communities
    llm = FakeLLM({"Bạn đang viết báo cáo": '{"title": "Tiêu đề thật", "summary": "Tóm tắt từ LLM."}'})
    communities = build_communities(sample_env.store, llm, progress=False)
    assert all(c["generated_by"] == "llm" for c in communities) and len(llm.calls) == len(communities)
    build_communities(sample_env.store, llm, progress=False)  # nội dung cụm không đổi → không gọi lại
    assert len(llm.calls) == len(communities)
