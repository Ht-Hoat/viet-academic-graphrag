"""Chạy cả bộ câu hỏi qua các pipeline, lưu kết quả và bảng tổng hợp.

Thư mục kết quả (mặc định results/):
    answers.jsonl        — mỗi dòng: 1 câu hỏi × 1 phương pháp (câu trả lời, ngữ cảnh, nguồn, thời gian, điểm)
    summary.json / .md   — bảng tổng hợp theo phương pháp × loại câu hỏi (dán .md vào báo cáo)
    manual_grading.csv   — file để nhóm chấm tay: điền cột "grade" (đúng / một phần / sai) rồi chạy lại summarize
"""
import csv
import json
from pathlib import Path

from src import config
from src.evaluation.metrics import evidence_hit, source_hit, summarize, to_markdown

GRADE_VALUES = {"đúng": 1.0, "dung": 1.0, "1": 1.0, "1.0": 1.0, "một phần": 0.5, "mot phan": 0.5, "0.5": 0.5,
                "sai": 0.0, "0": 0.0, "0.0": 0.0}
KEEP_FIELDS = ("answer", "contexts", "sources", "chunks", "latency", "timings", "search_type", "seed_entities",
               "graph_paths", "communities", "initial_ranks", "map_filtered")


def run_questions(pipelines: dict, questions: list[dict], generate: bool = True, progress: bool = True) -> list[dict]:
    """Mỗi câu hỏi chạy qua mọi pipeline. Một câu lỗi không làm dừng cả lượt — lỗi được ghi vào dòng đó."""
    jobs = [(q, key, p) for q in questions for key, p in pipelines.items()]
    if progress:
        from tqdm import tqdm

        jobs = tqdm(jobs, desc="Đánh giá", unit="lượt")
    rows = []
    for question, key, pipeline in jobs:
        row = {"question_id": question["id"], "question": question["question"], "type": question["type"],
               "ground_truth": question["ground_truth"], "method": pipeline.method, "method_key": key}
        try:
            result = pipeline.query(question["question"], generate=generate)
            row.update({field: result[field] for field in KEEP_FIELDS if field in result})
            row["source_hit"] = source_hit(result, question["sources"])
            row["evidence_hit"] = evidence_hit(result, question["evidence"])
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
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


def export_manual_grading(rows: list[dict], directory=None) -> Path:
    """CSV để chấm tay. Mở bằng Excel (đã có BOM nên không lỗi dấu), điền cột grade: đúng / một phần / sai."""
    path = Path(directory or config.RESULTS_DIR) / "manual_grading.csv"
    previous = load_grades(path) if path.exists() else {}
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "type", "method", "question", "ground_truth", "answer", "grade", "note"])
        for row in rows:
            old = previous.get((row["question_id"], row["method"]))
            writer.writerow([row["question_id"], row.get("type"), row["method"], row["question"],
                             row.get("ground_truth"), row.get("answer") or row.get("error") or "",
                             "" if old is None else old, ""])
    return path


def load_grades(path) -> dict:
    """(question_id, method) → điểm 1 / 0.5 / 0. Ô trống hoặc giá trị lạ bị bỏ qua."""
    grades = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            value = GRADE_VALUES.get(str(record.get("grade") or "").strip().lower())
            if value is not None:
                grades[(record["question_id"], record["method"])] = value
    return grades


def write_summary(rows: list[dict], directory=None, grades: dict | None = None) -> list[dict]:
    directory = Path(directory or config.RESULTS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, grades)
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "summary.md").write_text(to_markdown(summary) + "\n", encoding="utf-8")
    return summary
