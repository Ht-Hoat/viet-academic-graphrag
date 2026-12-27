"""Lắp các pipeline từ dữ liệu đã dựng (vector index, đồ thị, tóm tắt cụm) — dùng chung cho CLI, đánh giá và giao diện.

Các pipeline dùng CHUNG một vector index, một embedder, một reranker (khi cần) và một LLM để so sánh công bằng.
"""
from src import config
from src import llm as llm_module

METHOD_KEYS = tuple(config.METHODS)
DEFAULT_METHOD_KEYS = tuple(config.DEFAULT_METHODS)


def parse_methods(value) -> list[str]:
    """"all" | "naive,graph" | ["naive", "rerank"] → danh sách key hợp lệ theo thứ tự chuẩn.
    """
    if value in (None, "", "all"):
        return list(DEFAULT_METHOD_KEYS)
    items = value.split(",") if isinstance(value, str) else list(value)
    keys = [item.strip().lower() for item in items if item.strip()]
    known = (*METHOD_KEYS, *config.EXPERIMENTS)
    unknown = [key for key in keys if key not in known]
    if unknown:
        raise ValueError(f"Phương pháp không hợp lệ: {', '.join(unknown)} (chọn trong {', '.join(known)}, all)")
    return [key for key in known if key in keys]


def resolve_llm(llm="auto"):
    """"auto": có cấu hình LLM trong .env thì dùng, chưa có thì None (chỉ truy hồi được)."""
    if llm != "auto":
        return llm
    return llm_module.get_llm() if llm_module.is_configured() else None


def index_embedder(directory=None):
    """Embedder khớp với vector index đã dựng (đọc meta.json) — tránh nạp index bằng nhầm model embedding."""
    import json
    from pathlib import Path

    from src.retrieval.embeddings import HashEmbeddings, SentenceTransformerEmbeddings, get_embeddings

    meta_path = Path(directory or config.INDEX_DIR) / "meta.json"
    if not meta_path.exists():
        return get_embeddings()
    name = json.loads(meta_path.read_text(encoding="utf-8"))["embedding_model"]
    if name.startswith("hash-"):
        return HashEmbeddings(int(name.split("-", 1)[1]))
    return SentenceTransformerEmbeddings(name)


def is_offline(embedder) -> bool:
    """Index dựng bằng embedding giả lập (chế độ chạy thử) → dùng luôn re-ranker giả lập cho đồng bộ."""
    return str(getattr(embedder, "model_name", "")).startswith("hash-")


def build_pipelines(methods="all", llm="auto", embedder=None, vectorstore=None, reranker=None, store=None,
                    communities=None) -> dict:
    """Trả {key: pipeline}. Thành phần nào không truyền vào thì nạp theo cấu hình .env / dữ liệu đã dựng."""
    from src.retrieval.vectorstore import VectorStore

    keys = parse_methods(methods)
    llm = resolve_llm(llm)
    embedder = embedder or getattr(vectorstore, "embedder", None) or index_embedder()
    vectorstore = vectorstore or VectorStore.load(embedder)
    pipelines = {}
    if "naive" in keys:
        from src.pipelines.naive_rag import NaiveRAG

        pipelines["naive"] = NaiveRAG(vectorstore, llm)
    if "rerank" in keys:
        from src.retrieval.reranker import get_reranker

        reranker = reranker or get_reranker("lexical" if is_offline(embedder) else None)
        from src.pipelines.rerank_rag import RerankRAG

        pipelines["rerank"] = RerankRAG(vectorstore, reranker, llm)
    if "graph" in keys:
        from src.graph.communities import load_communities
        from src.graph.store import get_store

        store = store or get_store()
        loaded_communities = load_communities() if communities is None else communities
        from src.pipelines.graph_rag import GraphRAG

        pipelines["graph"] = GraphRAG(store, llm, vectorstore=vectorstore, embedder=embedder,
                                      communities=loaded_communities)
    if any(key in keys for key in config.EXPERIMENTS):
        pipelines.update(_experiments(keys, llm, embedder, vectorstore, reranker, store, communities))
    return pipelines


def _experiments(keys, llm, embedder, vectorstore, reranker, store, communities) -> dict:
    """Các bản thí nghiệm dùng chung một GraphRAG đã lọc từ chung và một reranker nhớ điểm."""
    from src.graph.communities import load_communities
    from src.graph.generic import generic_entity_keys
    from src.graph.store import get_store
    from src.pipelines.graph_rag import GraphRAG
    from src.pipelines.graph_rerank import CachedReranker, PoolRerankRAG
    from src.pipelines.naive_rag import NaiveRAG
    from src.retrieval.reranker import get_reranker

    built = {}
    if "naive12" in keys:
        built["naive12"] = NaiveRAG(vectorstore, llm, top_k=12)
        built["naive12"].method = config.EXPERIMENTS["naive12"]
    graph = None
    if any(key in keys for key in ("graph_loc", "graph30", "graph60", "graph30_facts")):
        store = store or get_store()
        graph = GraphRAG(store, llm, vectorstore=vectorstore, embedder=embedder,
                         communities=load_communities() if communities is None else communities,
                         exclude=generic_entity_keys(store.entity_index(), vectorstore.chunks),
                         method=config.EXPERIMENTS["graph_loc"])
    if "graph_loc" in keys:
        built["graph_loc"] = graph
    shared = CachedReranker(reranker or get_reranker("lexical" if is_offline(embedder) else None))
    for key in ("rerank30", "graph30", "graph60", "graph30_facts"):
        if key in keys:
            built[key] = PoolRerankRAG(key, vectorstore, shared, llm, graph=None if key == "rerank30" else graph)
    return built
