"""Mỗi test chạy trong thư mục dữ liệu tạm, với embedding / re-ranker giả lập và không có LLM thật —
nên test chạy nhanh, không cần mạng, và không đụng vào dữ liệu thật dù máy đã có file .env."""
from types import SimpleNamespace

import pytest

from src import config, llm

_ORIGINAL = {name: value for name, value in vars(config).items() if name.isupper()}


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    config.set_data_root(tmp_path / "data")
    config.LLM_PROVIDER = config.LLM_MODEL = config.LLM_API_KEY = config.LLM_BASE_URL = ""
    config.EXTRACT_MODEL = config.JUDGE_MODEL = ""
    config.EMBEDDING_BACKEND, config.RERANKER_BACKEND, config.GRAPH_BACKEND = "hash", "lexical", "memory"
    config.LLM_REQUESTS_PER_MINUTE = 100_000
    for name in ("GROQ_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    llm._llm_cache.clear()
    yield
    for name, value in _ORIGINAL.items():
        setattr(config, name, value)


@pytest.fixture
def sample_env():
    """Kho mẫu đã dựng đủ: chunk, vector index (embedding giả lập), đồ thị mẫu, tóm tắt cụm dự phòng."""
    from src.data.chunker import chunk_documents
    from src.data.loader import load_corpus
    from src.graph.communities import build_communities
    from src.graph.extract import aggregate, write_graph
    from src.graph.memory_store import InMemoryGraphStore
    from src.graph.sample import sample_unit_results
    from src.retrieval.embeddings import HashEmbeddings
    from src.retrieval.vectorstore import VectorStore

    docs, _ = load_corpus(config.SAMPLE_DIR, progress=False)
    chunks = chunk_documents(docs)
    embedder = HashEmbeddings()
    vectorstore = VectorStore.build(chunks, embedder, progress=False)
    store = InMemoryGraphStore()
    write_graph(store, aggregate(sample_unit_results(chunks)))
    communities = build_communities(store, llm=None, progress=False)
    return SimpleNamespace(chunks=chunks, embedder=embedder, vectorstore=vectorstore, store=store,
                           communities=communities)
