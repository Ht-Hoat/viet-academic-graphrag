"""Độ đo không cần LLM (rẻ, tất định) và bảng tổng hợp theo phương pháp × loại câu hỏi.

- source_hit: trong các chunk truy hồi có chunk nào đến từ đúng tài liệu (và đúng trang, nếu có) chứa đáp án không.
- evidence_hit: tỉ lệ cụm từ bằng chứng ("evidence") xuất hiện trong ngữ cảnh truy hồi.
- latency: thời gian trả lời trung bình và trung vị.
Cộng thêm (nếu đã chạy) điểm RAGAS và điểm chấm tay.
"""
from collections import defaultdict
from statistics import mean, median

from src import config
from src.text import nfc


def source_hit(result: dict, references: list[tuple[str, int | None]]) -> float | None:
    if not references:
        return None
    chunks = result.get("chunks") or []
    if not chunks:
        # Global search trả cụm tri thức thay vì chunk: so với danh sách nguồn của các cụm đã dùng
        labels = " ".join(result.get("sources") or [])
        return 1.0 if any(source in labels for source, _ in references) else 0.0
    retrieved = {(chunk["source"], chunk.get("page")) for chunk in chunks}
    retrieved_files = {source for source, _ in retrieved}
    for source, page in references:
        matched = (source, page) in retrieved if page is not None else source in retrieved_files
        if matched:
            return 1.0
    return 0.0


def evidence_hit(result: dict, evidence: list[str]) -> float | None:
    if not evidence:
        return None
    haystack = nfc(" ".join(result.get("contexts") or [])).lower()
    return round(sum(nfc(item).lower() in haystack for item in evidence) / len(evidence), 3)


def _avg(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(mean(values), 3) if values else None


def summarize(rows: list[dict], grades: dict | None = None) -> list[dict]:
    """Một dòng cho mỗi (phương pháp, loại câu hỏi) + một dòng "all" cho mỗi phương pháp."""
    grades = grades or {}
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row.get("type") or "?")].append(row)
        groups[(row["method"], "all")].append(row)

    method_order = list(config.METHODS.values())
    type_order = [*config.QUESTION_TYPES, "all"]
    summary = []
    for (method, qtype), items in sorted(groups.items(), key=lambda kv: (
            method_order.index(kv[0][0]) if kv[0][0] in method_order else 99,
            type_order.index(kv[0][1]) if kv[0][1] in type_order else 98)):
        ok = [r for r in items if not r.get("error")]
        latencies = [r["latency"] for r in ok if r.get("latency") is not None]
        entry = {
            "method": method,
            "type": qtype,
            "n": len(items),
            "errors": len(items) - len(ok),
            "source_hit": _avg(r.get("source_hit") for r in ok),
            "evidence_hit": _avg(r.get("evidence_hit") for r in ok),
            "latency_mean": round(mean(latencies), 3) if latencies else None,
            "latency_median": round(median(latencies), 3) if latencies else None,
        }
        for metric in config.RAGAS_METRICS:
            entry[metric] = _avg((r.get("ragas") or {}).get(metric) for r in ok)
        graded = [grades[(r["question_id"], method)] for r in items if (r["question_id"], method) in grades]
        entry["manual_accuracy"] = round(mean(graded), 3) if graded else None
        entry["manual_graded"] = len(graded)
        summary.append(entry)
    return summary


COLUMNS = [("method", "Phương pháp"), ("type", "Loại câu"), ("n", "Số câu"), ("errors", "Lỗi"),
           ("source_hit", "Đúng nguồn"), ("evidence_hit", "Có bằng chứng"),
           ("faithfulness", "Faithfulness"), ("answer_relevancy", "Answer Rel."),
           ("context_precision", "Ctx Precision"), ("context_recall", "Ctx Recall"),
           ("manual_accuracy", "Chấm tay"), ("latency_mean", "Latency TB (s)")]


def to_markdown(summary: list[dict]) -> str:
    """Bảng Markdown, bỏ các cột chưa có số liệu (VD chưa chạy RAGAS / chưa chấm tay)."""
    columns = [(key, label) for key, label in COLUMNS if any(row.get(key) is not None for row in summary)]
    lines = ["| " + " | ".join(label for _, label in columns) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for row in summary:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            cells.append("—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
