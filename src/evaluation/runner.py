"""Chạy cả bộ câu hỏi qua các pipeline, lưu kết quả và bảng tổng hợp.

Thư mục kết quả (mặc định results/):
    answers.jsonl        — mỗi dòng: 1 câu hỏi × 1 phương pháp (câu trả lời, ngữ cảnh, nguồn, thời gian, điểm)
    summary.json / .md   — bảng tổng hợp theo phương pháp × loại câu hỏi (dán .md vào báo cáo)
    manual_grading.csv   — file chấm tay (đúng / một phần / sai) — xem src/evaluation/grading.py
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from src import config
from src.llm import capture_usage
from src.pipelines import base, graph_rag
from src.evaluation.metrics import evidence_hit, source_metrics, summarize, to_markdown

KEEP_FIELDS = ("answer", "naive_top_k", "contexts", "sources", "chunks", "latency", "timings", "search_type", "seed_entities",
               "graph_paths", "communities", "initial_ranks", "map_filtered", "candidates", "graph_candidates",
               "rerank_scores", "vector_candidates", "path_candidates", "reranker_model",
               "reranker_backend", "graph_chunks_used", "analysis_fallback")


def prompt_hash() -> str:
    """Fingerprint templates across methods independently of question and retrieved text."""
    templates = [graph_rag.ANALYZE_PROMPT, base.ANSWER_PROMPT, base.NOT_FOUND,
                 graph_rag.MAP_PROMPT, graph_rag.REDUCE_PROMPT]
    return hashlib.sha256(json.dumps(templates, ensure_ascii=False).encode()).hexdigest()


def run_questions(
    pipelines: dict,
    questions: list[dict],
    generate: bool = True,
    progress: bool = True,
    run_meta: dict | None = None,
) -> list[dict]:
    """Mỗi câu hỏi chạy qua mọi pipeline. Một câu lỗi không làm dừng cả lượt — lỗi được ghi vào dòng đó."""
    jobs = [(q, key, p) for q in questions for key, p in pipelines.items()]
    if progress:
        from tqdm import tqdm

        jobs = tqdm(jobs, desc="Đánh giá", unit="lượt")
    digest = prompt_hash()
    rows = []
    for question, key, pipeline in jobs:
        row = {"question_id": question["id"], "question": question["question"], "type": question["type"],
               "ground_truth": question["ground_truth"], "method": pipeline.method, "method_key": key,
               "prompt_hash": digest}
        if run_meta:
            row.update(run_meta)
        try:
            with capture_usage() as calls:
                result = pipeline.query(question["question"], generate=generate)
            row.update({field: result[field] for field in KEEP_FIELDS if field in result})
            row.update(source_metrics(result, question["sources"]))
            row["evidence_hit"] = evidence_hit(result, question["evidence"])
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        if calls:
            totals = Counter()
            for usage in calls:
                totals.update(usage)
            row["token_usage"] = dict(totals)
        rows.append(row)
    return rows


def save_rows(rows: list[dict], directory=None) -> Path:
    directory = Path(directory or config.RESULTS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "answers.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return path


def load_rows(directory=None) -> list[dict]:
    path = Path(directory or config.RESULTS_DIR) / "answers.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path} — chạy `python -m src.cli evaluate` trước")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_summary(rows: list[dict], directory=None, grades: dict | None = None) -> list[dict]:
    directory = Path(directory or config.RESULTS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, grades)
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "summary.md").write_text(to_markdown(summary) + "\n", encoding="utf-8")
    return summary
