"""Hàm phụ cho giao diện Streamlit (app.py) — tách riêng để test được mà không cần cài Streamlit."""
import json
import re
import textwrap

from src import config

TYPE_COLORS = {
    "PERSON": "#F4B183", "ORG": "#9DC3E6", "PAPER": "#D9D9D9", "METHOD": "#A9D18E", "TOOL": "#FFD966",
    "DATASET": "#C9A0DC", "METRIC": "#F8CBAD", "TASK": "#8FD3C8", "CONCEPT": "#E2E2E2",
}
TYPE_LABELS = {
    "PERSON": "Người", "ORG": "Tổ chức", "PAPER": "Bài báo", "METHOD": "Mô hình / phương pháp", "TOOL": "Công cụ",
    "DATASET": "Bộ dữ liệu", "METRIC": "Độ đo", "TASK": "Bài toán", "CONCEPT": "Khái niệm",
}
# màu cột biểu đồ theo thứ tự phương pháp: Naive RAG, RAG + Re-ranking, GraphRAG
METHOD_COLORS = ["#9AA5B8", "#2C5E9E", "#C0703A"]
QUESTION_TYPE_LABELS = {"all": "Tất cả", "single-hop": "Một bước", "multi-hop": "Nhiều bước", "global": "Tổng quan"}
TIMING_LABELS = {"analyze": "phân tích câu hỏi", "vector": "tìm đoạn văn", "rerank": "xếp hạng lại",
                 "graph": "duyệt đồ thị", "communities": "chọn cụm", "generate": "sinh câu trả lời"}
# key trong summary.json → (tên hiển thị, giải thích, cao hơn là tốt hơn?)
METRICS = {
    "manual_accuracy": ("Chấm tay", "Điểm người chấm: đúng 1, một phần 0,5, sai 0.", True),
    "source_hit": ("Đúng trang nguồn", "Tỉ lệ câu mà ngữ cảnh có trang tài liệu chứa đáp án.", True),
    "evidence_hit": ("Có câu bằng chứng", "Tỉ lệ cụm từ bằng chứng của đáp án xuất hiện trong ngữ cảnh.", True),
    "faithfulness": ("Faithfulness", "RAGAS (LLM chấm): câu trả lời có bám vào ngữ cảnh không.", True),
    "answer_relevancy": ("Answer Relevancy", "RAGAS (LLM chấm): câu trả lời có đúng trọng tâm câu hỏi không.", True),
    "context_precision": ("Context Precision", "RAGAS (LLM chấm): đoạn liên quan có nằm ở đầu ngữ cảnh không.", True),
    "context_recall": ("Context Recall", "RAGAS (LLM chấm): ngữ cảnh có đủ thông tin của đáp án chuẩn không.", True),
    "latency_mean": ("Thời gian TB (giây)", "Thời gian trả lời trung bình một câu, chạy trên CPU.", False),
}
GRADE_BADGES = {1.0: ("Đúng", "green"), 0.5: ("Một phần", "orange"), 0.0: ("Sai", "red")}
RAGAS_SHORT = {"faithfulness": "Faithfulness", "answer_relevancy": "Answer Rel.", "context_precision": "Ctx Precision",
               "context_recall": "Ctx Recall"}

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~<$])")


def escape_md(text) -> str:
    """Hiện nguyên văn một đoạn trích trong st.markdown: không để dấu *, #, $ … biến thành định dạng."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def _escape(text) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def _quote(text) -> str:
    return f'"{_escape(text)}"'


def _label(text, width: int = 24, max_lines: int = 3) -> str:
    """Tên dài (VD tên bài báo) xuống dòng cho gọn; quá max_lines dòng thì cắt và thêm "…"."""
    lines = textwrap.wrap(str(text), width) or [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: width - 1] + "…"
    return '"' + "\\n".join(_escape(line) for line in lines) + '"'


def subgraph_to_dot(subgraph: dict, max_nodes: int = 60, layout: str = "dot") -> str:
    """Đồ thị con (nodes/edges) → chuỗi DOT cho st.graphviz_chart. Thực thể xuất phát được viền đậm.
    layout="twopi": vẽ toả tròn quanh thực thể xuất phát (hợp với vùng lân cận của một thực thể);
    "neato": vẽ tự do (hợp với một cụm)."""
    nodes = subgraph.get("nodes", [])[:max_nodes]
    keep = {node["id"] for node in nodes}
    graph_attrs = 'rankdir=LR, bgcolor="transparent", fontname="Arial"'
    if layout != "dot":
        graph_attrs += f', layout={layout}, overlap=false, splines=true, ranksep=2.4, sep="+8"'
        seed = next((node["id"] for node in nodes if node.get("seed")), None)
        if seed is not None and layout == "twopi":
            graph_attrs += f", root={_quote(seed)}"
    lines = ["digraph G {", f"  graph [{graph_attrs}];",
             '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11, color="#5B6472"];',
             '  edge [fontname="Arial", fontsize=9, color="#7F7F7F", fontcolor="#5B6472"];']
    for node in nodes:
        color = TYPE_COLORS.get(node.get("type"), "#E2E2E2")
        extra = ', penwidth=3, color="#15233F"' if node.get("seed") else ""
        lines.append(f"  {_quote(node['id'])} [label={_label(node['label'])}, fillcolor={_quote(color)}{extra}];")
    for edge in subgraph.get("edges", []):
        if edge["source"] in keep and edge["target"] in keep:
            label = edge["label"].replace("_", " ")
            lines.append(f"  {_quote(edge['source'])} -> {_quote(edge['target'])} [label={_quote(label)}];")
    lines.append("}")
    return "\n".join(lines)


def trim_subgraph(subgraph: dict, max_nodes: int) -> dict:
    """Giữ tối đa max_nodes thực thể CÓ quan hệ với thực thể khác trong hình (bỏ ô đứng lẻ cho hình đỡ rối),
    theo thứ tự sẵn có (cụm: thực thể quan trọng trước)."""
    edges = subgraph.get("edges", [])
    linked = {edge["source"] for edge in edges} | {edge["target"] for edge in edges}
    nodes = [node for node in subgraph.get("nodes", []) if node["id"] in linked][:max_nodes]
    keep = {node["id"] for node in nodes}
    return {"nodes": nodes, "edges": [e for e in edges if e["source"] in keep and e["target"] in keep]}


def relation_lines(paths: list[dict]) -> list[str]:
    """Các quan hệ (không lặp) trên những đường đi, viết dạng "A → quan hệ → B" để đọc nhanh."""
    lines, seen = [], set()
    for path in paths:
        names = {node["key"]: node["name"] for node in path["nodes"]}
        for rel in path["rels"]:
            key = (rel["source"], rel["type"], rel["target"])
            if key not in seen:
                seen.add(key)
                lines.append(f"{names.get(rel['source'], rel['source'])} → {rel['type'].replace('_', ' ')} → "
                             f"{names.get(rel['target'], rel['target'])}")
    return lines


def friendly_error(exc: BaseException) -> str:
    """Lỗi hay gặp khi chạy mô hình trên máy Windows → câu giải thích dễ hiểu; lỗi khác giữ nguyên."""
    text = f"{type(exc).__name__}: {exc}"
    if "WinError 4551" in text or "Application Control" in text:
        return ("Windows (Application Control / Smart App Control) đang chặn một thư viện mà mô hình cần "
                "(thường là PyTorch), nên máy này chưa chạy được bước tìm kiếm. Tab Đồ thị tri thức và "
                f"Kết quả đánh giá vẫn dùng được. Chi tiết: {text}")
    return text


def timing_text(timings: dict) -> str:
    return " · ".join(f"{TIMING_LABELS.get(key, key)} {value:.1f} s" for key, value in timings.items())


def fmt_number(value: int) -> str:
    """2723 → "2.723" (dấu chấm ngăn hàng nghìn như cách viết tiếng Việt)."""
    return f"{value:,}".replace(",", ".")


def load_summary(directory=None) -> list[dict]:
    path = (directory or config.RESULTS_DIR) / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def metric_rows(summary: list[dict], qtype: str = "all") -> list[dict]:
    """Bảng chỉ số × phương pháp cho một loại câu hỏi: [{"Chỉ số": tên, "<phương pháp>": giá trị, …}].
    Bỏ chỉ số mà không phương pháp nào có giá trị (VD chưa chạy RAGAS hoặc chưa chấm tay)."""
    rows = [row for row in summary if row.get("type") == qtype]
    table = []
    for key, (label, _, _) in METRICS.items():
        if any(row.get(key) is not None for row in rows):
            table.append({"Chỉ số": label, **{row["method"]: row.get(key) for row in rows}})
    return table


def load_answers(directory=None) -> list[dict]:
    path = (directory or config.RESULTS_DIR) / "answers.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def question_cases(rows: list[dict], grades: dict | None = None) -> list[dict]:
    """Gom câu trả lời đã lưu theo câu hỏi (giữ thứ tự xuất hiện) để xem lại từng câu cùng điểm chấm tay."""
    grades = grades or {}
    cases = {}
    for row in rows:
        qid = row["question_id"]
        case = cases.setdefault(qid, {"id": qid, "type": row.get("type"), "question": row.get("question", ""),
                                      "ground_truth": row.get("ground_truth", ""), "answers": {}})
        case["answers"][row["method"]] = {
            "answer": row.get("answer") or row.get("error") or "",
            "sources": row.get("sources") or [],
            "latency": row.get("latency"),
            "search_type": row.get("search_type"),
            "ragas": row.get("ragas") or {},
            "grade": grades.get((qid, row["method"])),
        }
    return list(cases.values())


def grades_differ(case: dict) -> bool:
    """Các phương pháp được chấm khác nhau ở câu này (bỏ qua câu trả lời chưa chấm)."""
    values = {answer["grade"] for answer in case["answers"].values() if answer["grade"] is not None}
    return len(values) > 1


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
