"""Giao diện demo: hỏi đáp và so sánh 3 pipeline, xem đồ thị tri thức, xem kết quả đánh giá.

Chạy:  streamlit run app.py
Dùng dữ liệu demo (sau khi chạy `python -m src.cli demo`):  streamlit run app.py -- --data-dir data/demo
"""
import argparse
import sys
from pathlib import Path

import streamlit as st

from src import config

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir")
_args, _ = parser.parse_known_args(sys.argv[1:])
if _args.data_dir:
    config.set_data_root(Path(_args.data_dir).resolve())

from src.data.chunker import source_label  # noqa: E402  (import sau khi đặt thư mục dữ liệu)
from src.pipelines.graph_rag import communities_to_subgraph  # noqa: E402
from src.ui import TYPE_COLORS, load_summary, status, subgraph_to_dot  # noqa: E402

st.set_page_config(page_title="Hỏi đáp tài liệu học thuật tiếng Việt", page_icon="📚", layout="wide")

EXAMPLES = [
    "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?",
    "Công cụ tách từ mà PhoBERT sử dụng thuộc bộ công cụ nào?",
    "PhoBERT được tiền huấn luyện trên dữ liệu gì?",
    "Tổng quan các chủ đề chính trong kho tài liệu là gì?",
]


@st.cache_resource(show_spinner="Đang nạp index, mô hình và đồ thị...")
def get_pipelines(methods: tuple, with_llm: bool):
    from src.pipelines.factory import build_pipelines

    return build_pipelines(list(methods), llm="auto" if with_llm else None)


@st.cache_data
def get_communities():
    from src.graph.communities import load_communities

    return load_communities()


def show_result(result: dict):
    tag = f" · {result['search_type']}" if result.get("search_type") else ""
    st.markdown(f"#### {result['method']}{tag}")
    st.caption(f"⏱ {result['latency']} giây — " + ", ".join(f"{k} {v}s" for k, v in result["timings"].items()))
    if result["answer"]:
        st.markdown(result["answer"])
    else:
        st.info("Chế độ chỉ truy hồi: chưa sinh câu trả lời.")
    with st.expander(f"Nguồn ({len(result['sources'])})"):
        for source in result["sources"]:
            st.markdown(f"- {source}")
    if result.get("graph_paths"):
        with st.expander(f"Đường quan hệ trên đồ thị ({len(result['graph_paths'])})", expanded=True):
            if result.get("seed_entities"):
                st.markdown("**Thực thể xuất phát:** " + ", ".join(result["seed_entities"]))
            for fact in result["graph_paths"]:
                st.markdown(f"- {fact}")
    if result.get("subgraph", {}).get("nodes"):
        with st.expander("Đồ thị con", expanded=True):
            st.graphviz_chart(subgraph_to_dot(result["subgraph"]))
    if result.get("initial_ranks"):
        st.caption("Vị trí ban đầu (vector search) của các chunk được giữ lại: "
                   + ", ".join(map(str, result["initial_ranks"])))
    with st.expander(f"Ngữ cảnh truy hồi ({len(result['contexts'])})"):
        chunks = result.get("chunks") or []
        offset = len(result["contexts"]) - len(chunks)
        for i, context in enumerate(result["contexts"]):
            label = source_label(chunks[i - offset]["source"], chunks[i - offset]["page"]) if i >= offset else ""
            st.markdown(f"**[{i + 1}]** {label}")
            st.text(context)


# ===== Thanh bên =====
state = status()
with st.sidebar:
    st.header("Cấu hình")
    st.markdown(f"**Dữ liệu:** `{config.DATA_DIR}`")
    for key, label in (("chunks", "Chunk"), ("index", "Vector index"), ("graph", "Đồ thị"), ("communities", "Tóm tắt cụm")):
        st.markdown(("✅ " if state[key] else "❌ ") + label)
    st.markdown(("✅ LLM: " if state["llm"] else "⚠️ LLM: ") + state["llm_name"])
    methods = st.multiselect("Phương pháp", list(config.METHODS), default=list(config.METHODS),
                             format_func=config.METHODS.get)
    retrieval_only = st.checkbox("Chỉ truy hồi (không gọi LLM)", value=not state["llm"], disabled=not state["llm"])

if not state["index"]:
    st.error("Chưa có vector index. Chạy `python -m src.cli prepare` rồi `python -m src.cli index` "
             "(hoặc `python -m src.cli demo --offline` rồi mở `streamlit run app.py -- --data-dir data/demo`).")
    st.stop()

tab_ask, tab_graph, tab_eval = st.tabs(["Hỏi đáp", "Đồ thị tri thức", "Kết quả đánh giá"])

with tab_ask:
    st.title("Hỏi đáp tài liệu học thuật tiếng Việt")
    example = st.selectbox("Câu hỏi mẫu", ["(tự nhập)"] + EXAMPLES)
    question = st.text_input("Câu hỏi", value="" if example == "(tự nhập)" else example)
    if st.button("Hỏi", type="primary", disabled=not question.strip() or not methods):
        pipelines = get_pipelines(tuple(methods), state["llm"])
        columns = st.columns(len(methods))
        for column, key in zip(columns, methods):
            with column:
                with st.spinner(f"{config.METHODS[key]}..."):
                    try:
                        show_result(pipelines[key].query(question, generate=not retrieval_only))
                    except Exception as exc:
                        st.error(f"{type(exc).__name__}: {exc}")

with tab_graph:
    communities = get_communities()
    if not communities:
        st.info("Chưa có tóm tắt cụm — chạy `python -m src.cli build-graph` rồi `python -m src.cli communities`.")
    else:
        st.subheader(f"{len(communities)} cụm tri thức (Leiden)")
        st.markdown(" ".join(f"<span style='background:{color};padding:2px 6px;border-radius:4px;color:#000'>"
                             f"{etype}</span>" for etype, color in TYPE_COLORS.items()), unsafe_allow_html=True)
        titles = {c["id"]: c["title"] for c in communities}
        chosen = st.multiselect("Chọn cụm để vẽ", list(titles), default=[communities[0]["id"]],
                                format_func=lambda cid: f"C{cid}: {titles[cid]}")
        selected = [c for c in communities if c["id"] in chosen]
        if selected:
            st.graphviz_chart(subgraph_to_dot(communities_to_subgraph(selected), max_nodes=80))
        for c in communities:
            with st.expander(f"C{c['id']} — {c['title']} ({c['size']} thực thể)"):
                st.markdown(c["summary"])
                st.caption("Nguồn: " + "; ".join(c.get("sources", [])))

with tab_eval:
    summary = load_summary()
    if not summary:
        st.info("Chưa có kết quả — chạy `python -m src.cli evaluate`.")
    else:
        import pandas as pd

        table = pd.DataFrame(summary).dropna(axis=1, how="all")
        st.dataframe(table, use_container_width=True, hide_index=True)
        metrics = [m for m in ("source_hit", "evidence_hit", *config.RAGAS_METRICS, "manual_accuracy", "latency_mean")
                   if m in table]
        metric = st.selectbox("Biểu đồ theo chỉ số", metrics)
        chart = table[table["type"] != "all"].pivot(index="type", columns="method", values=metric)
        st.bar_chart(chart)
