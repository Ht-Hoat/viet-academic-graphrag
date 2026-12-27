"""Đọc và kiểm tra bộ câu hỏi đánh giá (data/eval/questions.json).

Mỗi câu hỏi:
    {
      "id": "q01",                                   # tuỳ chọn, thiếu thì tự đánh số
      "question": "PhoBERT dựa trên mô hình nào?",
      "ground_truth": "PhoBERT dựa trên RoBERTa ...", # đáp án chuẩn do nhóm viết
      "type": "single-hop" | "multi-hop" | "global",
      "sources": ["02_phobert.pdf#2"],                # tài liệu (và trang) chứa đáp án — để đo truy hồi đúng nguồn
      "evidence": ["RoBERTa"]                         # tuỳ chọn: cụm từ phải có trong ngữ cảnh truy hồi
    }
"""
import json
from collections import Counter
from pathlib import Path

from src import config


class QuestionFileError(ValueError):
    pass


def parse_source(ref) -> tuple[str, int | None]:
    """"file.pdf#3" → ("file.pdf", 3); "file.pdf" → ("file.pdf", None); {"source", "page"} cũng được."""
    if isinstance(ref, dict):
        page = ref.get("page")
        return Path(str(ref.get("source", ""))).name, int(page) if page not in (None, "") else None
    name, _, page = str(ref).partition("#")
    return Path(name.strip()).name, int(page) if page.strip().isdigit() else None


def load_questions(path=None, *, exact_text=False) -> list[dict]:
    path = Path(path or config.EVAL_QUESTIONS)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có bộ câu hỏi {path} — xem mẫu ở {config.SAMPLE_QUESTIONS}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise QuestionFileError(f"{path} không phải JSON hợp lệ: {exc}") from exc
    if not isinstance(raw, list):
        raise QuestionFileError(f"{path} phải là một danh sách câu hỏi")

    questions, problems, seen = [], [], set()
    for i, item in enumerate(raw, 1):
        where = f"câu {i}"
        if not isinstance(item, dict) or not str(item.get("question", "")).strip():
            problems.append(f"{where}: thiếu 'question'")
            continue
        qid = str(item.get("id") or f"q{i:03d}")
        if qid in seen:
            problems.append(f"{where}: trùng id '{qid}'")
        seen.add(qid)
        qtype = item.get("type")
        if qtype not in config.QUESTION_TYPES:
            problems.append(f"{where} ({qid}): 'type' phải là một trong {', '.join(config.QUESTION_TYPES)}")
        if not str(item.get("ground_truth", "")).strip():
            problems.append(f"{where} ({qid}): thiếu 'ground_truth'")
        if exact_text:
            for key in ("question", "ground_truth"):
                if not isinstance(item.get(key), str) or item[key] != item[key].strip():
                    problems.append(f"{where} ({qid}): {key} không đúng nguyên văn")
        questions.append({
            "id": qid,
            "question": str(item["question"]).strip(),
            "ground_truth": str(item.get("ground_truth", "")).strip(),
            "type": qtype,
            "sources": [parse_source(ref) for ref in item.get("sources") or []],
            "evidence": [str(e) for e in item.get("evidence") or []],
        })
    if problems:
        raise QuestionFileError("Bộ câu hỏi có lỗi:\n  - " + "\n  - ".join(problems))
    return questions


def describe(questions: list[dict]) -> dict:
    counts = Counter(q["type"] for q in questions)
    return {"total": len(questions), **{t: counts.get(t, 0) for t in config.QUESTION_TYPES},
            "with_sources": sum(1 for q in questions if q["sources"])}
