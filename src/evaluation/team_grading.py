"""Chia việc chấm cho nhiều người: mỗi người một file Excel, câu trả lời giấu tên phương pháp, có phần chấm chéo.

- Mọi câu trả lời của một câu hỏi do cùng một người chấm, để so các phương pháp không bị lẫn chênh lệch giữa người chấm.
- Mỗi người chấm thêm vài câu của người kế tiếp (chấm chéo) để đo độ đồng thuận.
- Hai phương pháp có câu trả lời giống hệt nhau thì chỉ hiện một dòng, điểm dùng cho cả hai.
Khoá đổi nhãn về tên phương pháp nằm ở khoa/khoa.json — người chấm không mở.
"""
import json
import random
import re
import string
from collections import Counter
from itertools import combinations
from pathlib import Path

from src.evaluation.grading import _kappa, parse_grade

HEADERS = ["Mã câu", "Câu hỏi", "Đáp án chuẩn", "Nhãn", "Câu trả lời", "Điểm", "Ghi chú (không bắt buộc)"]
KEY_PATH = Path("khoa") / "khoa.json"
GUIDE = [
    "CÁCH CHẤM",
    "1. Chỉ so câu trả lời với cột Đáp án chuẩn. Không tra thêm tài liệu, không hỏi người chấm khác.",
    "2. Mỗi câu hỏi có vài dòng (A, B, C…) là câu trả lời của các hệ thống khác nhau, đã xáo thứ tự. Chấm liền một lượt.",
    "3. Chọn trong ô Điểm: đúng / một phần / sai.",
    "",
    "đúng: đủ các ý chính, không có thông tin sai. Viết khác, dài hơn hoặc thêm chi tiết đúng vẫn là đúng.",
    "một phần: đúng hướng nhưng thiếu ý quan trọng, hoặc ý chính đúng nhưng kèm chi tiết phụ sai.",
    "sai: sai ý chính, bịa, lạc đề, hoặc trả lời “Tôi không tìm thấy thông tin…”.",
    "Câu có mã g (hỏi tổng quan): nêu được khoảng 2/3 số ý trở lên là đúng, ít nhất 1 ý là một phần, không có ý nào là sai.",
    "",
    "Đáp án chuẩn có vẻ sai thì để trống ô Điểm và ghi lý do vào Ghi chú.",
    "Đừng mở thư mục khoa trước khi cả nhóm chấm xong. Chấm xong lưu đúng tên file này.",
]


def assign(qids: list[str], graders: int, overlap: int, seed: int = 0) -> list[list[str]]:
    """Chia đều câu hỏi; mỗi người nhận thêm `overlap` câu của người kế tiếp."""
    order = list(qids)
    random.Random(seed).shuffle(order)
    own = [order[i::graders] for i in range(graders)]
    return [own[i] + (own[(i + 1) % graders][:overlap] if graders > 1 else []) for i in range(graders)]


def make_files(rows: list[dict], directory, graders: int = 4, overlap: int = 4, seed: int = 0) -> list[tuple[Path, int, int]]:
    """rows: question_id, question, ground_truth, method, answer. Trả [(file, số câu, số dòng)]."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    folder = Path(directory)
    if (folder / KEY_PATH).exists():
        raise FileExistsError(f"{folder} đã có file chấm — không ghi đè để khỏi mất điểm đang chấm")
    by_question = {}
    for row in rows:
        answer = re.sub(r"\[C\d+\]", "", row.get("answer") or "")
        row = {**row, "answer": re.sub(r" +([.,!?])", r"\1", answer).strip()}
        by_question.setdefault(row["question_id"], []).append(row)
    key, shown = {}, {}
    for qid, items in by_question.items():
        answers = {}
        for row in sorted(items, key=lambda r: r["method"]):
            answers.setdefault(" ".join((row.get("answer") or "").split()), []).append(row)
        groups = list(answers.values())
        random.Random(f"{seed}:{qid}").shuffle(groups)
        shown[qid] = list(zip(string.ascii_uppercase, groups))
        key[qid] = {label: [r["method"] for r in group] for label, group in shown[qid]}

    report = []
    folder.mkdir(parents=True, exist_ok=True)
    order = {qid: i for i, qid in enumerate(by_question)}
    for number, qids in enumerate(assign(list(by_question), graders, overlap, seed), 1):
        book = Workbook()
        guide = book.active
        guide.title = "Hướng dẫn"
        for line in GUIDE:
            guide.append([line])
        guide["A1"].font = Font(bold=True, size=14)
        guide.column_dimensions["A"].width = 120
        sheet = book.create_sheet("Chấm điểm")
        sheet.append(HEADERS)
        for i, qid in enumerate(sorted(qids, key=order.get)):
            for label, group in shown[qid]:
                sheet.append([qid, group[0]["question"], group[0]["ground_truth"], label, group[0].get("answer") or "", "", ""])
                for cell in sheet[sheet.max_row]:
                    cell.data_type = "s" if cell.value else cell.data_type  # câu trả lời bắt đầu bằng "=" không thành công thức
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    if i % 2:
                        cell.fill = PatternFill("solid", fgColor="EEF3F8")
        for column, width in zip("ABCDEFG", (9, 34, 60, 7, 70, 12, 26)):
            sheet.column_dimensions[column].width = width
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        sheet.freeze_panes = "A2"
        choices = DataValidation(type="list", formula1='"đúng,một phần,sai"', allow_blank=True)
        sheet.add_data_validation(choices)
        choices.add(f"F2:F{sheet.max_row}")
        book.active = 0
        path = folder / f"cham_nguoi_{number}.xlsx"
        book.save(path)
        report.append((path, len(qids), sheet.max_row - 1))
    (folder / KEY_PATH).parent.mkdir(exist_ok=True)
    (folder / KEY_PATH).write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def weighted_kappa(pairs: list[tuple]) -> float | None:
    """Cohen κ tuyến tính trên thang 0, 0.5, 1, gộp các cặp như κ thường."""
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    expected = sum(abs(a - b) * n * m for a, n in left.items() for b, m in right.items())
    observed = sum(abs(a - b) for a, b in pairs)
    return round(1 - observed * len(pairs) / expected, 3) if expected else None


def merge_files(directory) -> dict:
    """Đọc các file đã chấm → điểm theo (câu, phương pháp). Chỗ hai người chấm lệch thì lấy trung bình và liệt kê ở "conflicts"."""
    from openpyxl import load_workbook

    folder = Path(directory)
    key = json.loads((folder / KEY_PATH).read_text(encoding="utf-8"))
    marks, missing, bad = {}, {}, []
    for path in sorted(folder.glob("cham_nguoi_*.xlsx")):
        for line, row in enumerate(load_workbook(path, read_only=True)["Chấm điểm"].iter_rows(min_row=2, values_only=True), 2):
            qid, label, value = row[0], row[3], row[5]
            if not qid:
                continue
            grade = parse_grade(value) if value not in (None, "") else None
            if grade is None:
                missing[path.name] = missing.get(path.name, 0) + (value in (None, ""))
                if value not in (None, ""):
                    bad.append((path.name, line, value))
                continue
            marks.setdefault((qid, label), {})[path.name] = grade
    pairs, conflicts, grades = [], [], {}
    for (qid, label), by_person in marks.items():
        pairs += list(combinations(by_person.values(), 2))
        if len(set(by_person.values())) > 1:
            conflicts.append((qid, label, by_person))
        for method in key[qid][label]:
            grades[(qid, method)] = sum(by_person.values()) / len(by_person)
    return {"grades": grades, "missing": {k: v for k, v in missing.items() if v}, "bad": bad, "conflicts": conflicts,
            "pairs": len(pairs), "agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
            "kappa": _kappa(pairs), "weighted_kappa": weighted_kappa(pairs)}


def summarize(grades: dict, groups: dict, types: dict) -> dict:
    """Điểm trung bình có trọng số, ước lượng cho cả bộ câu hỏi `types` ({mã câu: loại câu}).

    Câu mới và câu đổi đáp án được chấm hết; câu cũ chỉ chấm một mẫu, nên mỗi câu được nhân trọng số
    = số câu thật / số câu đã chấm trong cùng tầng (nhóm × loại câu). Chỉ tính câu mà MỌI phương pháp đều có điểm.
    """
    methods = sorted({m for _, m in grades})
    group = {q: name for name, qids in groups.items() for q in qids}
    old = "mau_30_cau_cu"
    qids = [q for q in dict.fromkeys(q for q, _ in grades) if all((q, m) in grades for m in methods)]
    stratum = {q: (group.get(q, old), kind) for q, kind in types.items()}
    total = Counter(stratum.values())
    graded = Counter(stratum[q] for q in qids)
    weight = {q: total[stratum[q]] / graded[stratum[q]] for q in qids}

    def mean(method, subset):
        size = sum(weight[q] for q in subset)
        return sum(weight[q] * grades[(q, method)] for q in subset) / size if size else None

    kinds = list(dict.fromkeys(types.values()))
    table = {m: {"all": mean(m, qids), **{k: mean(m, [q for q in qids if types[q] == k]) for k in kinds}} for m in methods}
    return {"questions": qids, "weight": weight, "stratum": {q: stratum[q] for q in qids}, "table": table}


def compare(grades: dict, summary: dict, a: str, b: str, kind: str | None = None, rounds: int = 20000, seed: int = 0) -> dict:
    """a − b trên cùng câu hỏi: chênh lệch có trọng số, KTC 95% (bootstrap theo tầng), p (hoán vị đổi dấu)."""
    import numpy as np

    qids = [q for q in summary["questions"] if kind is None or summary["stratum"][q][1] == kind]
    rng = np.random.default_rng(seed)
    w = np.array([summary["weight"][q] for q in qids])
    d = np.array([grades[(q, a)] - grades[(q, b)] for q in qids])
    diff = (w * d).sum() / w.sum()
    flipped = (rng.choice([-1, 1], (rounds, len(d))) * w * d).sum(1) / w.sum()
    boot = np.zeros(rounds)
    for stratum in sorted({summary["stratum"][q] for q in qids}):
        index = [i for i, q in enumerate(qids) if summary["stratum"][q] == stratum]
        picked = rng.choice(index, (rounds, len(index)))
        boot += (w[picked] * d[picked]).sum(1)
    low, high = np.percentile(boot / w.sum(), [2.5, 97.5])
    return {"diff": float(diff), "low": float(low), "high": float(high), "win": int((d > 0).sum()), "lose": int((d < 0).sum()),
            "p": float((np.abs(flipped) >= abs(diff) - 1e-12).mean())}


COMPARISONS = [("RAG + Re-ranking", "Naive RAG"), ("GraphRAG", "Naive RAG"), ("RAG + Re-ranking", "GraphRAG"),
               ("GraphRAG (lọc từ chung)", "GraphRAG"), ("Re-ranking 30 (vector)", "RAG + Re-ranking"),
               ("Re-ranking 50 + đồ thị 10", "RAG + Re-ranking"),
               ("Re-ranking 30 (vector + đồ thị + quan hệ)", "Re-ranking 30 (vector)")]


def main(directory="results/thi_nghiem/cham_4_nguoi") -> str:
    """python -m src.evaluation.team_grading [thư mục] — ghép các file đã chấm, in kết quả và ghi ket_qua_cham.md."""
    from src.evaluation.questions import load_questions

    folder = Path(directory)
    if not (folder / KEY_PATH).exists():
        raise SystemExit(f"Thiếu {folder / KEY_PATH}: xin thư mục khoa từ người tạo file chấm.")
    merged = merge_files(folder)
    lines = ["# Kết quả chấm tay của nhóm", "", f"Dòng chưa có điểm: {merged['missing'] or 'không'}"]
    lines += [f"Điểm không hợp lệ: {name} dòng {line}: {value!r}" for name, line, value in merged["bad"]]
    if merged["pairs"]:
        lines.append(f"Chấm chéo: {merged['pairs']} dòng, trùng nhau {merged['agreement']:.1%}, kappa {merged['kappa']}, "
                     f"kappa trọng số tuyến tính {merged['weighted_kappa']}")
    lines += ["", f"Dòng hai người chấm lệch (lấy trung bình): {len(merged['conflicts'])}"]
    lines += [f"- {qid} {label}: " + ", ".join(f"{k}={v:g}" for k, v in people.items())
              for qid, label, people in merged["conflicts"]]
    groups = json.loads((folder / KEY_PATH.parent / "nhom_cau.json").read_text(encoding="utf-8"))
    grades = merged["grades"]
    result = summarize(grades, groups, {q["id"]: q["type"] for q in load_questions()})
    kinds = list(next(iter(result["table"].values())))
    lines += ["", f"Điểm trung bình (đúng 1, một phần 0,5, sai 0) có trọng số, {len(result['questions'])} câu đủ điểm:", "",
              "| Phương pháp | " + " | ".join(kinds) + " |", "|---" * (len(kinds) + 1) + "|"]
    lines += [f"| {m} | " + " | ".join("—" if v is None else f"{v:.3f}" for v in row.values()) + " |"
              for m, row in sorted(result["table"].items(), key=lambda item: -item[1]["all"])]
    lines += ["", "| So sánh | Loại câu | Chênh lệch | KTC 95% | p | Hơn / thua (câu) |", "|---|---|---|---|---|---|"]
    for a, b in COMPARISONS:
        for kind in (None, "multi-hop"):
            if a in result["table"] and b in result["table"]:
                c = compare(grades, result, a, b, kind)
                lines.append(f"| {a} − {b} | {kind or 'tất cả'} | {c['diff']:+.3f} | [{c['low']:+.3f}; {c['high']:+.3f}] | "
                             f"{c['p']:.4f} | {c['win']} / {c['lose']} |")
    text = "\n".join(lines) + "\n"
    (folder / "ket_qua_cham.md").write_text(text, encoding="utf-8")
    print(text)
    return text


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:2])
