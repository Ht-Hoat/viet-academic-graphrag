"""Pipeline GraphRAG trên đồ thị mẫu: nối thực thể, câu đa bước, Local / Global search."""
import pytest

from src import config
from src.data.chunker import Chunk
from src.pipelines.graph_rag import (GraphRAG, heuristic_type, merge_chunks, question_relation_hints,
                                     question_type_hints, rank_paths)
from src.ui import subgraph_to_dot
from tests.fakes import FakeLLM


@pytest.fixture
def rag(sample_env):
    return GraphRAG(sample_env.store, None, vectorstore=sample_env.vectorstore, communities=sample_env.communities)


def test_phan_loai_cau_hoi_va_goi_y():
    assert heuristic_type("Tổng quan các chủ đề chính trong kho tài liệu là gì?") == "GLOBAL"
    assert heuristic_type("PhoBERT dựa trên mô hình nào?") == "LOCAL"
    assert heuristic_type("Mô tả tổng quanh") == "LOCAL"  # không khớp nhầm giữa từ
    assert question_type_hints("Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?") == {"ORG"}
    assert question_type_hints("Mô hình PhoBERT được đánh giá ra sao?") == {"METHOD"}
    assert question_relation_hints("Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?") == {"đề_xuất", "sử_dụng"}


def test_cau_da_buoc_tim_dung_duong_qua_thuc_the_trung_gian(rag):
    result = rag.query("Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?", generate=False)
    assert result["search_type"] == "Local" and result["seed_entities"] == ["PhoBERT"]
    assert result["graph_paths"][0] == "PhoBERT --(sử dụng)--> RoBERTa; Facebook AI --(đề xuất)--> RoBERTa"
    assert result["contexts"][0].startswith("Quan hệ trong đồ thị tri thức: PhoBERT")
    assert any(s.startswith("Đồ thị tri thức:") for s in result["sources"])
    assert {n["label"] for n in result["subgraph"]["nodes"]} >= {"PhoBERT", "RoBERTa", "Facebook AI"}


def test_hai_thuc_the_trong_cau_hoi_dung_duong_ngan_nhat(rag):
    result = rag.query("ViT5 và BARTpho dựa trên những mô hình nào?", generate=False)
    assert set(result["seed_entities"]) == {"ViT5", "BARTpho"}
    assert any("BARTpho --(sử dụng)--> BART" in p for p in result["graph_paths"][:3])
    assert any("ViT5 --(sử dụng)--> T5" in p for p in result["graph_paths"][:3])


def test_ngu_canh_gop_chunk_do_thi_va_vector_khong_trung(rag):
    result = rag.query("PhoBERT dùng công cụ tách từ nào?", generate=False)
    ids = [c["id"] for c in result["chunks"]]
    assert len(ids) == len(set(ids)) and ids
    assert set(result["timings"]) >= {"analyze", "graph", "vector"}


def test_llm_trich_thuc_the_va_sinh_cau_tra_loi(rag):
    llm = FakeLLM({"Phân tích câu hỏi": '{"type": "LOCAL", "entities": ["mô hình PhoBERT"]}',
                   "Trả lời:": "Facebook AI [1]."})
    rag.llm = llm
    result = rag.query("Ai phát triển nền tảng của nó?")  # tên thực thể chỉ có trong output phân tích của LLM
    assert result["seed_entities"] == ["PhoBERT"] and result["answer"] == "Facebook AI [1]."
    assert len(llm.calls) == 2 and "PhoBERT --(sử dụng)--> RoBERTa" in llm.calls[1]


def test_llm_tra_rac_thi_dung_luat_tu_khoa(rag):
    rag.llm = FakeLLM(default="không phải json")
    assert rag.analyze("Xu hướng nghiên cứu chính là gì?") == {
        "type": "GLOBAL", "entities": [], "analysis_fallback": True}


def test_global_search_map_reduce(rag):
    llm = FakeLLM({"Phân tích câu hỏi": '{"type": "GLOBAL", "entities": []}',
                   "báo cáo tóm tắt một cụm": '{"answer": "Ý từ một cụm.", "score": 80}',
                   "tổng hợp thành câu trả lời": "Các chủ đề chính là ... [C0]"})
    rag.llm = llm
    result = rag.query("Tổng quan các chủ đề chính trong kho tài liệu là gì?")
    assert result["search_type"] == "Global" and result["answer"].startswith("Các chủ đề chính")
    assert result["map_filtered"] and len(result["communities"]) == 5
    assert result["sources"][0].startswith("Cụm tri thức C") and result["contexts"]


def test_ep_che_do_global_bo_qua_phan_loai_cua_llm(rag, monkeypatch):
    monkeypatch.setattr(config, "GRAPH_SEARCH_MODE", "global")
    rag.llm = FakeLLM({"Phân tích câu hỏi": '{"type": "LOCAL", "entities": ["PhoBERT"]}',
                       "báo cáo tóm tắt một cụm": '{"answer": "Ý từ một cụm.", "score": 80}',
                       "tổng hợp thành câu trả lời": "Tổng hợp [C0]"})
    assert rag.query("PhoBERT được dùng ở đâu?")["search_type"] == "Global"


def test_global_khong_cum_nao_du_diem_thi_ve_local(rag):
    rag.llm = FakeLLM({"Phân tích câu hỏi": '{"type": "GLOBAL", "entities": ["PhoBERT"]}',
                       "báo cáo tóm tắt một cụm": '{"answer": "không liên quan", "score": 5}',
                       "Trả lời:": "..."})
    assert rag.query("Tổng quan về PhoBERT?")["search_type"] == "Local"


def test_global_moi_luot_map_deu_loi_thi_bao_loi(rag):
    class Broken(FakeLLM):
        def invoke(self, prompt):
            if "báo cáo tóm tắt một cụm" in prompt:
                raise RuntimeError("API sập")
            return super().invoke(prompt)

    rag.llm = Broken({"Phân tích câu hỏi": '{"type": "GLOBAL", "entities": []}'})
    with pytest.raises(RuntimeError, match="map"):
        rag.query("Tổng quan các chủ đề chính?")


def test_chua_co_cum_thi_cau_global_chay_local(sample_env):
    rag = GraphRAG(sample_env.store, None, vectorstore=sample_env.vectorstore, communities=[])
    assert rag.query("Tổng quan các chủ đề chính?", generate=False)["search_type"] == "Local"


def test_noi_thuc_the_bang_embedding_khi_viet_khac(sample_env):
    rag = GraphRAG(sample_env.store, None, vectorstore=sample_env.vectorstore)
    assert rag.linker.link("?", ["PhoBERT-base"])[0]["name"] == "PhoBERT-base"
    assert rag.linker.link("?", ["bộ công cụ VnCoreNLP"])[0]["name"] == "VnCoreNLP"  # khớp theo từ


def test_merge_chunks_xen_ke_bo_trung_theo_ngan_sach():
    vector = [Chunk("v1", "a" * 10, "a.pdf", 1), Chunk("v2", "b" * 10, "a.pdf", 2)]
    graph = [Chunk("v1", "a" * 10, "a.pdf", 1), Chunk("g1", "c" * 10, "b.pdf", 1)]
    assert [c.id for c in merge_chunks(vector, graph, 35)] == ["v1", "v2", "g1"]
    assert [c.id for c in merge_chunks(vector, graph, 25)] == ["v1", "v2"]
    assert [c.id for c in merge_chunks(vector, graph, 5)] == ["v1"]  # chunk đầu luôn được giữ


def test_rank_paths_uu_tien_duong_noi_hai_thuc_the():
    def path(*keys):
        nodes = [{"key": k, "name": k, "type": "METHOD"} for k in keys]
        rels = [{"source": a, "type": "sử_dụng", "target": b, "weight": 1} for a, b in zip(keys, keys[1:])]
        return {"nodes": nodes, "rels": rels}

    short, bridge = path("a", "x"), path("a", "m", "b")
    assert rank_paths([short, bridge, short], {"a", "b"}, set())[0] is bridge
    assert len(rank_paths([short, short], {"a"}, set())) == 1


def test_subgraph_to_dot(rag):
    result = rag.query("Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?", generate=False)
    dot = subgraph_to_dot(result["subgraph"])
    assert dot.startswith("digraph G {") and '"phobert"' in dot and "penwidth=3" in dot and "->" in dot
    escaped = subgraph_to_dot({"nodes": [{"id": 'a"b', "label": 'tên "lạ"'}], "edges": []})
    assert '"a\\"b" [label="tên \\"lạ\\""' in escaped  # dấu ngoặc kép trong tên được thoát, DOT không vỡ
