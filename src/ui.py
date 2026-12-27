"""Hàm phụ cho giao diện Streamlit (app.py) — tách riêng để test được mà không cần cài Streamlit."""
import json
import re
import textwrap
from pathlib import Path

from src import config
from src.data.chunker import source_label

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
    "source_recall": ("Tỷ lệ nguồn tìm được", "Trung bình tỷ lệ nguồn chuẩn tìm được trên từng câu.", True),
    "all_sources_hit": ("Đủ mọi nguồn", "Tỷ lệ câu tìm được toàn bộ nguồn chuẩn (khớp đến trang).", True),
    "all_files": ("Đủ mọi tệp", "Tỷ lệ câu tìm được toàn bộ tệp PDF nguồn chuẩn (không xét số trang).", True),
    "source_hit": ("Có ít nhất một nguồn", "Tỉ lệ câu mà ngữ cảnh có trang tài liệu chứa đáp án.", True),
    "evidence_hit": ("Có câu bằng chứng", "Tỉ lệ cụm từ bằng chứng của đáp án xuất hiện trong ngữ cảnh.", True),
    "faithfulness": ("Faithfulness", "RAGAS (LLM chấm): câu trả lời có bám vào ngữ cảnh không.", True),
    "answer_relevancy": ("Answer Relevancy", "RAGAS (LLM chấm): câu trả lời có đúng trọng tâm câu hỏi không.", True),
    "context_precision": ("Context Precision", "RAGAS (LLM chấm): đoạn liên quan có nằm ở đầu ngữ cảnh không.", True),
    "context_recall": ("Context Recall", "RAGAS (LLM chấm): ngữ cảnh có đủ thông tin của đáp án chuẩn không.", True),
    "latency_mean": ("Thời gian TB (giây)", "Thời gian trả lời trung bình một câu, chạy trên CPU.", False),
}
GRADE_BADGES = {1.0: ("Đúng", "green"), 0.75: ("0,75 (TB 2 người)", "blue"), 0.5: ("Một phần", "orange"),
                0.25: ("0,25 (TB 2 người)", "orange"), 0.0: ("Sai", "red")}
RAGAS_SHORT = {"faithfulness": "Faithfulness", "answer_relevancy": "Answer Rel.", "context_precision": "Ctx Precision",
               "context_recall": "Ctx Recall"}
EXPERIMENT_DIR_NAME = "thi_nghiem"
TEAM_GRADING_DIR_NAME = "cham_4_nguoi"
EXPERIMENT_ANSWERS_FILE = "cau_tra_loi.jsonl"
OFFLINE_REPORT_REL = Path("bo_sung_offline") / "bao_cao.json"
OFFLINE_METRICS = ("source_recall", "all_sources_hit", "all_files")
MAIN_COMPARISONS = (("RAG + Re-ranking", "Naive RAG"), ("GraphRAG", "Naive RAG"), ("RAG + Re-ranking", "GraphRAG"))

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~<$])")
_HTML_ANGLE = re.compile(r"(\\*)(<|>)")
_SCHEME_SEP = re.compile(r"(\\*)(://)")
_WWW_DOT = re.compile(r"(?i)\b(www)(\\*)\.")
_EMAIL = re.compile(r"(?i)\b([A-Za-z0-9._%+\-]+)@([A-Za-z0-9\-]+(?:\\?\.[A-Za-z0-9\-]+)+)")
_BRACKET_OR_BANG = re.compile(r"(\\*)(!(?=\\*\[)|\[|\])")
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_BLOCK_PREFIX = re.compile(r"^[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+|>[ \t]*)*$")


def escape_md(text) -> str:
    """Hiện nguyên văn một đoạn trích trong st.markdown: không để dấu *, #, $ … biến thành định dạng."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def _escape_even_bs(match: re.Match) -> str:
    bs, ch = match.group(1), match.group(2)
    return f"{bs}\\{ch}" if len(bs) % 2 == 0 else match.group(0)


def _defang_email(match: re.Match) -> str:
    local, domain = match.group(1), match.group(2)
    domain_safe = re.sub(r"(\\*)\.", lambda m: f"{m.group(1)}\\." if len(m.group(1)) % 2 == 0 else m.group(0), domain)
    return f"{local}@{domain_safe}"


def _is_safe_citation(text: str, start: int, end: int) -> bool:
    if start > 0 and text[start - 1] in ("\\", "!"):
        return False
    after = text[end:]
    if after.startswith("("):
        return False
    if after.startswith(":"):
        line_start = text.rfind("\n", 0, start) + 1
        if _BLOCK_PREFIX.match(text[line_start:start]):
            return False
    return True


def _defang_chunk(chunk: str) -> str:
    chunk = _HTML_ANGLE.sub(_escape_even_bs, chunk)
    chunk = _SCHEME_SEP.sub(_escape_even_bs, chunk)
    chunk = _WWW_DOT.sub(lambda m: f"{m.group(1)}{m.group(2)}\\." if len(m.group(2)) % 2 == 0 else m.group(0), chunk)
    chunk = _EMAIL.sub(_defang_email, chunk)
    chunk = _BRACKET_OR_BANG.sub(_escape_even_bs, chunk)
    return chunk


def escape_answer(text) -> str:
    """Vô hiệu hóa ảnh, link (inline/reference), HTML, autolink <...>, URL trần (://, www., email);
    vẫn giữ danh sách, đậm, nghiêng và trích dẫn số [n]."""
    src = str(text)
    parts, pos = [], 0
    for match in _CITATION.finditer(src):
        if _is_safe_citation(src, match.start(), match.end()):
            parts.append(_defang_chunk(src[pos:match.start()]))
            parts.append(match.group(0))
            pos = match.end()
    parts.append(_defang_chunk(src[pos:]))
    return "".join(parts)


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


def load_answers(directory=None, filename: str = "answers.jsonl") -> list[dict]:
    path = Path(directory or config.RESULTS_DIR) / filename
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _row_sources(row: dict) -> list[str]:
    if row.get("sources"):
        return list(row["sources"])
    seen, out = set(), []
    for chunk in row.get("chunks") or []:
        if isinstance(chunk, dict) and chunk.get("source"):
            label = source_label(chunk["source"], chunk.get("page"))
            if label not in seen:
                seen.add(label)
                out.append(label)
    return out


def _read_question_types(questions_path, answer_rows: list[dict]) -> dict[str, str]:
    qpath = Path(questions_path) if questions_path is not None else Path(config.EVAL_QUESTIONS)
    if qpath.exists():
        try:
            from src.evaluation.questions import load_questions

            return {q["id"]: q["type"] for q in load_questions(qpath)}
        except Exception:  # noqa: BLE001  (fallback sang loại câu có sẵn trong cau_tra_loi.jsonl)
            pass
    return {row["question_id"]: row["type"] for row in answer_rows if row.get("question_id") and row.get("type")}


def load_experiment_data(exp_dir=None, questions_path=None, offline_report_path=None) -> dict:
    """Đọc bộ 130 câu (`results/thi_nghiem/`), chỉ số truy hồi bổ sung (`results/bo_sung_offline/bao_cao.json`)
    và điểm chấm tay 4 người (`cham_4_nguoi/`, chỉ đọc).

    Chỉ giữ 3 phương pháp chính trong `config.METHODS`. Thiếu tệp thì trả danh sách `missing_files`, không sập.
    """
    from src.evaluation import team_grading

    folder = Path(exp_dir) if exp_dir is not None else Path(config.RESULTS_DIR) / EXPERIMENT_DIR_NAME
    main_methods = list(config.METHODS.values())
    order = {name: i for i, name in enumerate(main_methods)}
    missing_files, errors = [], []
    summary_rows, all_answers = [], []

    summary_path = folder / "summary.json"
    if summary_path.exists():
        try:
            raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_rows = [dict(row) for row in raw_summary if row.get("method") in order]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Không đọc được {summary_path.name}: {exc}")
    else:
        missing_files.append(f"{EXPERIMENT_DIR_NAME}/summary.json")

    answers_path = folder / EXPERIMENT_ANSWERS_FILE
    if answers_path.exists():
        try:
            all_answers = load_answers(folder, EXPERIMENT_ANSWERS_FILE)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Không đọc được {EXPERIMENT_ANSWERS_FILE}: {exc}")
    else:
        missing_files.append(f"{EXPERIMENT_DIR_NAME}/{EXPERIMENT_ANSWERS_FILE}")
    answers = [row for row in all_answers if row.get("method") in order]

    grades, grading_meta, comparisons = {}, None, {}
    team_dir = folder / TEAM_GRADING_DIR_NAME
    key_path = team_dir / team_grading.KEY_PATH
    groups_path = team_dir / team_grading.KEY_PATH.parent / "nhom_cau.json"
    xlsx_files = sorted(team_dir.glob("cham_nguoi_*.xlsx")) if team_dir.exists() else []
    team_missing = []
    if not xlsx_files:
        team_missing.append(f"{EXPERIMENT_DIR_NAME}/{TEAM_GRADING_DIR_NAME}/cham_nguoi_*.xlsx")
    if not key_path.exists():
        team_missing.append(f"{EXPERIMENT_DIR_NAME}/{TEAM_GRADING_DIR_NAME}/{team_grading.KEY_PATH.as_posix()}")
    if not groups_path.exists():
        team_missing.append(
            f"{EXPERIMENT_DIR_NAME}/{TEAM_GRADING_DIR_NAME}/{(team_grading.KEY_PATH.parent / 'nhom_cau.json').as_posix()}"
        )
    missing_files.extend(team_missing)

    if not team_missing:
        qtypes = _read_question_types(questions_path, all_answers)
        if not qtypes:
            missing_files.append("data/eval/questions.json")
        else:
            try:
                merged = team_grading.merge_files(team_dir)
                groups = json.loads(groups_path.read_text(encoding="utf-8"))
                team_summary = team_grading.summarize(merged["grades"], groups, qtypes)
                grades = merged["grades"]
                graded_qids = team_summary["questions"]
                counts = {"all": len(graded_qids)}
                for kind in config.QUESTION_TYPES:
                    counts[kind] = sum(1 for qid in graded_qids if qtypes.get(qid) == kind)
                table = team_summary["table"]
                if summary_rows:
                    for row in summary_rows:
                        method, kind = row.get("method"), row.get("type")
                        if method in table and kind in table[method]:
                            row["manual_accuracy"] = table[method][kind]
                            row["manual_graded"] = counts.get(kind, 0)
                else:
                    for method in main_methods:
                        if method not in table:
                            continue
                        for kind in (*config.QUESTION_TYPES, "all"):
                            if kind in table[method]:
                                summary_rows.append({
                                    "method": method,
                                    "type": kind,
                                    "n": sum(1 for q_kind in qtypes.values() if kind == "all" or q_kind == kind),
                                    "manual_accuracy": table[method][kind],
                                    "manual_graded": counts.get(kind, 0),
                                })
                for kind in ("all", *config.QUESTION_TYPES):
                    if not counts.get(kind):
                        continue
                    rows = []
                    for a, b in MAIN_COMPARISONS:
                        if a in table and b in table:
                            c = team_grading.compare(grades, team_summary, a, b, None if kind == "all" else kind)
                            rows.append({"a": a, "b": b, "so_sanh": f"{a} − {b}", **c})
                    if rows:
                        comparisons[kind] = rows
                grading_meta = {
                    "graded_questions": len(graded_qids),
                    "total_questions": len(qtypes),
                    "pairs": merged["pairs"],
                    "agreement": merged["agreement"],
                    "kappa": merged["kappa"],
                    "conflicts": len(merged["conflicts"]),
                    "missing": merged["missing"],
                    "bad": len(merged["bad"]),
                }
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Không đọc được điểm chấm tay trong {TEAM_GRADING_DIR_NAME}/: {exc}")

    # Gộp thêm source_recall, all_sources_hit, all_files từ báo cáo offline (chỉ cho 3 phương pháp chính)
    offline_path = (
        Path(offline_report_path) if offline_report_path is not None
        else Path(config.RESULTS_DIR) / OFFLINE_REPORT_REL
    )
    if offline_path.exists() and summary_rows:
        try:
            raw_offline = json.loads(offline_path.read_text(encoding="utf-8"))
            offline_map = {
                (item.get("method"), item.get("type")): item
                for item in raw_offline
                if item.get("method") in order and item.get("type")
            }
            for row in summary_rows:
                extra = offline_map.get((row.get("method"), row.get("type")))
                if extra:
                    for key in OFFLINE_METRICS:
                        if extra.get(key) is not None:
                            row[key] = extra[key]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Không đọc được {offline_path.name}: {exc}")

    summary_rows.sort(key=lambda row: order.get(row.get("method"), 99))
    return {
        "dir": folder,
        "summary": summary_rows,
        "answers": answers,
        "grades": grades,
        "grading_meta": grading_meta,
        "comparisons": comparisons,
        "missing_files": missing_files,
        "errors": errors,
    }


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
            "sources": _row_sources(row),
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
