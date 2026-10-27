"""Hàm phụ cho giao diện Streamlit (app.py) — tách riêng để test được mà không cần cài Streamlit."""
import json

from src import config

TYPE_COLORS = {
    "PERSON": "#F4B183", "ORG": "#9DC3E6", "PAPER": "#D9D9D9", "METHOD": "#A9D18E", "TOOL": "#FFD966",
    "DATASET": "#C9A0DC", "METRIC": "#F8CBAD", "TASK": "#8FD3C8", "CONCEPT": "#E2E2E2",
}


def _quote(text) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def subgraph_to_dot(subgraph: dict, max_nodes: int = 60) -> str:
    """Đồ thị con (nodes/edges) → chuỗi DOT cho st.graphviz_chart. Thực thể xuất phát được viền đậm."""
    nodes = subgraph.get("nodes", [])[:max_nodes]
    keep = {node["id"] for node in nodes}
    lines = ["digraph G {", '  graph [rankdir=LR, bgcolor="transparent", fontname="Arial"];',
             '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11];',
             '  edge [fontname="Arial", fontsize=9, color="#7F7F7F"];']
    for node in nodes:
        color = TYPE_COLORS.get(node.get("type"), "#E2E2E2")
        extra = ", penwidth=3" if node.get("seed") else ""
        lines.append(f"  {_quote(node['id'])} [label={_quote(node['label'])}, fillcolor={_quote(color)}{extra}];")
    for edge in subgraph.get("edges", []):
        if edge["source"] in keep and edge["target"] in keep:
            label = edge["label"].replace("_", " ")
            lines.append(f"  {_quote(edge['source'])} -> {_quote(edge['target'])} [label={_quote(label)}];")
    lines.append("}")
    return "\n".join(lines)


def load_summary(directory=None) -> list[dict]:
    path = (directory or config.RESULTS_DIR) / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def status() -> dict:
    """Những bước đã chạy xong — để giao diện báo người dùng còn thiếu gì."""
    from src import llm

    return {
        "chunks": config.CHUNKS_FILE.exists(),
        "index": (config.INDEX_DIR / "meta.json").exists(),
        "graph": config.GRAPH_FILE.exists() or config.GRAPH_BACKEND == "neo4j",
        "communities": config.COMMUNITIES_FILE.exists(),
        "llm": llm.is_configured(),
        "llm_name": llm.describe(),
    }
