"""Độ đo không cần LLM (rẻ, tất định) và bảng tổng hợp theo phương pháp × loại câu hỏi.

- source_hit: trong các chunk truy hồi có chunk nào đến từ đúng tài liệu (và đúng trang, nếu có) chứa đáp án không.
- evidence_hit: tỉ lệ cụm từ bằng chứng ("evidence") xuất hiện trong ngữ cảnh truy hồi.
- latency: thời gian trả lời trung bình và trung vị.
- answer_f1 / answer_recall: số âm tiết chung giữa câu trả lời và đáp án chuẩn (token-F1, và phần đáp án được nhắc tới).
Cộng thêm (nếu đã chạy) điểm RAGAS và điểm chấm tay.
"""
import re
from collections import Counter, defaultdict
from statistics import mean, median

from src import config
from src.text import nfc, words


def source_metrics(result: dict, references: list[tuple[str, int | None]]) -> dict:
    """Mỗi nguồn (tệp, trang tùy chọn) tính một lần. Global chỉ có nhãn tệp."""
    refs = set(references)
    if not refs:
        return dict(source_hit=None, source_recall=None, all_sources_hit=None)
    chunks = result.get("chunks") or []
    if chunks:
        retrieved = {(c["source"], c.get("page")) for c in chunks}
        files = {name for name, _ in retrieved}
        count = sum((name, page) in retrieved if page is not None else name in files
                    for name, page in refs)
    else:
        labels = " ".join(result.get("sources") or [])
        count = sum(name in labels for name, _ in refs)
    return dict(source_hit=float(count > 0), source_recall=count / len(refs),
                all_sources_hit=float(count == len(refs)))


def source_hit(result: dict, references: list[tuple[str, int | None]]) -> float | None:
    return source_metrics(result, references)["source_hit"]


def evidence_hit(result: dict, evidence: list[str]) -> float | None:
    if not evidence:
        return None
    haystack = nfc(" ".join(result.get("contexts") or [])).lower()
    return round(sum(nfc(item).lower() in haystack for item in evidence) / len(evidence), 3)


def answer_overlap(answer: str, truth: str) -> tuple[float, float] | None:
    """(token-F1, recall đáp án) theo âm tiết, bỏ số trích dẫn [1]. Không cần LLM, không thay được chấm tay."""
    got = Counter(words(re.sub(r"\[\d+\]", " ", answer or "")))
    want = Counter(words(truth))
    if not want:
        return None
    common = sum((got & want).values())
    recall = common / sum(want.values())
    precision = common / sum(got.values()) if got else 0.0
    f1 = 2 * precision * recall / (precision + recall) if common else 0.0
    return round(f1, 3), round(recall, 3)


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

    method_order = [*config.METHODS.values(), *config.EXPERIMENTS.values()]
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
            "source_recall": _avg(r.get("source_recall") for r in ok),
            "all_sources_hit": _avg(r.get("all_sources_hit") for r in ok),
            "evidence_hit": _avg(r.get("evidence_hit") for r in ok),
            "latency_mean": round(mean(latencies), 3) if latencies else None,
            "latency_median": round(median(latencies), 3) if latencies else None,
        }
        overlaps = [answer_overlap(r["answer"], r.get("ground_truth", "")) for r in ok if r.get("answer")]
        entry["answer_f1"] = _avg(o[0] for o in overlaps if o)
        entry["answer_recall"] = _avg(o[1] for o in overlaps if o)
        for metric in config.RAGAS_METRICS:
            entry[metric] = _avg((r.get("ragas") or {}).get(metric) for r in ok)
        graded = [grades[(r["question_id"], method)] for r in items if (r["question_id"], method) in grades]
        entry["manual_accuracy"] = round(mean(graded), 3) if graded else None
        entry["manual_graded"] = len(graded)
        summary.append(entry)
    return summary


COLUMNS = [("method", "Phương pháp"), ("type", "Loại câu"), ("n", "Số câu"), ("errors", "Lỗi"),
           ("source_hit", "Có ít nhất một nguồn"), ("source_recall", "Tỷ lệ nguồn tìm được"),
           ("all_sources_hit", "Đủ mọi nguồn"), ("evidence_hit", "Có bằng chứng"),
           ("answer_f1", "Token-F1"), ("answer_recall", "Recall đáp án"),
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
