"""Test hợp đồng của tầng lưu đồ thị, chạy y hệt nhau trên cả hai backend.

- "memory" (NetworkX + JSON): luôn chạy.
- "neo4j" (Cypher thật): chỉ chạy khi đặt NEO4J_TEST_URI. CẢNH BÁO: test xoá toàn bộ Entity/Chunk/Community
  trong database được trỏ tới — đừng trỏ vào DB đang chứa đồ thị thật.

    NEO4J_TEST_URI=bolt://localhost:7687 python -m pytest tests/test_graph_store.py
"""
import os

import pytest

from src.data.chunker import Chunk
from src.graph.extract import aggregate
from src.pipelines.graph_rag import path_to_text

TEST_URI = os.getenv("NEO4J_TEST_URI")

CHUNKS = [Chunk("bert-1", "BERT do Devlin et al. 2018 đề xuất, dựa trên Transformer.", "bert.pdf", 1),
          Chunk("bert-2", "Devlin et al. 2018 làm việc tại Google AI Language.", "bert.pdf", 2),
          Chunk("gpt-1", "GPT do Radford et al. 2018 đề xuất, cũng dựa trên Transformer.", "gpt.pdf", 1),
          Chunk("gpt-2", "Radford et al. 2018 là công trình của OpenAI.", "gpt.pdf", 2)]
EXTRACTIONS = [
    ([CHUNKS[0]], {"entities": [["BERT", "METHOD"], ["Devlin et al. 2018", "PAPER"], ["Transformer", "METHOD"]],
                   "relations": [["Devlin et al. 2018", "đề_xuất", "BERT"], ["BERT", "dựa_trên", "Transformer"]]}),
    ([CHUNKS[1]], {"entities": [["Devlin et al. 2018", "PAPER"], ["Google AI Language", "ORG"]],
                   "relations": [["Devlin et al. 2018", "thuộc_về", "Google AI Language"]]}),
    ([CHUNKS[2]], {"entities": [["GPT", "METHOD"], ["Radford et al. 2018", "PAPER"], ["Transformer", "METHOD"]],
                   "relations": [["Radford et al. 2018", "đề_xuất", "GPT"], ["GPT", "dựa_trên", "Transformer"]]}),
    ([CHUNKS[3]], {"entities": [["Radford et al. 2018", "PAPER"], ["OpenAI", "ORG"]],
                   "relations": [["Radford et al. 2018", "thuộc_về", "OpenAI"]]}),
]


@pytest.fixture(params=["memory", "neo4j"])
def store(request, tmp_path):
    if request.param == "memory":
        from src.graph.memory_store import InMemoryGraphStore

        graph_store = InMemoryGraphStore(path=tmp_path / "graph.json")
    else:
        if not TEST_URI:
            pytest.skip("Đặt NEO4J_TEST_URI để chạy test trên Neo4j thật")
        from src.graph.store import Neo4jGraphStore

        graph_store = Neo4jGraphStore(uri=TEST_URI)
    graph = aggregate(EXTRACTIONS)
    graph_store.clear()
    graph_store.write_graph(graph["chunks"], graph["entities"], graph["relations"])
    yield graph_store
    graph_store.close()


def texts(paths):
    return [path_to_text(path) for path in paths]


def test_ghi_du_node_va_canh(store):
    stats = store.stats()
    assert (stats["entities"], stats["relations"], stats["chunks"]) == (7, 6, 4) and stats["mentions"] > 0


def test_expand_paths_giu_node_trung_gian_va_dung_chieu(store):
    found = texts(store.expand_paths(["bert"], hops=2, max_degree=50, limit=20))
    assert "Devlin et al. 2018 --(đề xuất)--> BERT" in found
    assert "Devlin et al. 2018 --(đề xuất)--> BERT; Devlin et al. 2018 --(thuộc về)--> Google AI Language" in found


def test_expand_paths_loc_theo_loai_diem_cuoi(store):
    found = texts(store.expand_paths(["bert"], hops=2, max_degree=50, limit=20, end_types=["ORG"]))
    assert found == ["Devlin et al. 2018 --(đề xuất)--> BERT; Devlin et al. 2018 --(thuộc về)--> Google AI Language"]


def test_expand_paths_khong_di_xuyen_hub(store):
    found = texts(store.expand_paths(["bert"], hops=2, max_degree=1, limit=20))
    assert found and all("Google AI Language" not in t and "GPT" not in t for t in found)


def test_shortest_paths_noi_hai_thuc_the(store):
    found = texts(store.shortest_paths([("bert", "gpt")], max_hops=4))
    assert found == ["BERT --(sử dụng)--> Transformer; GPT --(sử dụng)--> Transformer"]


def test_doc_thuc_the_quan_he_va_chunk(store):
    assert {row["key"] for row in store.entity_index()} >= {"bert", "gpt", "openai"}
    assert store.search_entities("Google AI", 3)[0]["key"] == "google ai language"
    among = store.relations_among(["bert", "transformer", "devlin et al. 2018"], 10)
    assert {(r["source"], r["type"], r["target"]) for r in among} == {
        ("devlin et al. 2018", "đề_xuất", "bert"), ("bert", "sử_dụng", "transformer")}
    assert all(r["source_name"] and r["target_name"] for r in among)
    assert {row["id"] for row in store.chunks_by_ids(["bert-2", "khong-co"])} == {"bert-2"}
    top = store.chunks_for_entities(["devlin et al. 2018", "bert"], 1)
    assert top[0]["id"] == "bert-1" and top[0]["hits"] == 2


def test_luu_cum_va_nap_lai(store, tmp_path):
    store.set_communities({"bert": 0, "transformer": 0, "gpt": 0},
                          [{"id": 0, "title": "Mô hình ngôn ngữ", "summary": "...", "size": 3,
                            "member_keys": ["bert", "gpt", "transformer"]}])
    assert store.stats()["communities"] == 1
    if hasattr(store, "load"):
        from src.graph.memory_store import InMemoryGraphStore

        reloaded = InMemoryGraphStore(path=store.path)
        assert reloaded.stats() == store.stats()
