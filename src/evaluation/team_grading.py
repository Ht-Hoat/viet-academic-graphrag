"""Chia việc chấm cho nhiều người: mỗi người một file Excel, câu trả lời giấu tên phương pháp, có phần chấm chéo.

- Mọi câu trả lời của một câu hỏi do cùng một người chấm, để so các phương pháp không bị lẫn chênh lệch giữa người chấm.
- Mỗi người chấm thêm vài câu của người kế tiếp (chấm chéo) để đo độ đồng thuận.
- Hai phương pháp có câu trả lời giống hệt nhau thì chỉ hiện một dòng, điểm dùng cho cả hai.
Khoá đổi nhãn về tên phương pháp nằm ở khoa/khoa.json — người chấm không mở.
"""
import json
import random
import string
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


def merge_files(directory) -> dict:
    """Đọc các file đã chấm → điểm theo (câu, phương pháp). Chỗ hai người chấm lệch thì chưa tính, liệt kê ở "conflicts"."""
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
            continue
        for method in key[qid][label]:
            grades[(qid, method)] = next(iter(by_person.values()))
    return {"grades": grades, "missing": {k: v for k, v in missing.items() if v}, "bad": bad, "conflicts": conflicts,
            "pairs": len(pairs), "agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
            "kappa": _kappa(pairs) if pairs else None}


def summarize(grades: dict, groups: dict | None = None, total_old: int = 86) -> dict:
    """Điểm trung bình mỗi phương pháp, chỉ trên các câu mà MỌI phương pháp đều đã có điểm (để so công bằng).

    groups (khoa/nhom_cau.json): thêm ước lượng cho cả bộ câu hỏi — 30 câu mẫu đại diện cho `total_old` câu cũ không đổi.
    """
    methods = sorted({m for _, m in grades})
    qids = [q for q in dict.fromkeys(q for q, _ in grades) if all((q, m) in grades for m in methods)]

    def mean(method, subset):
        values = [grades[(q, method)] for q in subset]
        return sum(values) / len(values) if values else None

    table = {}
    for method in methods:
        row = {"all": mean(method, qids)}
        if groups:
            sizes = {"moi": len(groups["moi"]), "doi_dap_an": len(groups["doi_dap_an"]), "mau_30_cau_cu": total_old}
            parts = {name: mean(method, [q for q in qids if q in set(groups[name])]) for name in sizes}
            row.update(parts)
            row["uoc_luong_ca_bo"] = (None if None in parts.values()
                                      else sum(parts[n] * sizes[n] for n in sizes) / sum(sizes.values()))
        table[method] = row
    return {"questions": len(qids), "table": table}


def main(directory="results/thi_nghiem/cham_4_nguoi") -> None:
    """python -m src.evaluation.team_grading [thư mục] — ghép các file đã chấm và in kết quả."""
    folder = Path(directory)
    if not (folder / KEY_PATH).exists():
        raise SystemExit(f"Thiếu {folder / KEY_PATH}: xin thư mục khoa từ người tạo file chấm.")
    merged = merge_files(folder)
    print("Dòng chưa có điểm:", merged["missing"] or "không")
    for name, line, value in merged["bad"]:
        print(f"Điểm không hợp lệ: {name} dòng {line}: {value!r}")
    if merged["missing"] or merged["bad"]:
        print("→ Chưa đủ điểm, bảng dưới chỉ là TẠM THỜI.")
    if merged["pairs"]:
        print(f"Chấm chéo: {merged['pairs']} dòng, trùng nhau {merged['agreement']:.1%}, kappa {merged['kappa']}")
    print(f"Hai người chấm lệch (chưa tính vào bảng): {len(merged['conflicts'])}")
    for qid, label, people in merged["conflicts"]:
        print(f"  {qid} {label}: " + ", ".join(f"{k}={v:g}" for k, v in people.items()))
    groups_path = folder / KEY_PATH.parent / "nhom_cau.json"
    result = summarize(merged["grades"], json.loads(groups_path.read_text(encoding="utf-8")) if groups_path.exists() else None)
    print(f"\nĐiểm trung bình (đúng 1, một phần 0,5, sai 0) trên {result['questions']} câu đủ điểm mọi phương pháp")
    for method, row in result["table"].items():
        print(f"- {method}: " + ", ".join(f"{k} {'—' if v is None else format(v, '.3f')}" for k, v in row.items()))


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:2])
