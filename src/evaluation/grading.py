"""Chấm tay câu trả lời: file chấm, file chấm đổi tên phương pháp thành A/B/C, đọc điểm và ghép điểm.

Quy trình (xem thêm docs/HUONG_DAN.md):
    python -m src.cli grade-blind     # results/cham_tay/cham_ABC.csv + khoa_ABC.csv (đừng mở khoá khi đang chấm)
    ... điền cột grade: đúng / một phần / sai ...
    python -m src.cli grade-merge     # đổi A/B/C về tên phương pháp, ghi vào results/manual_grading.csv
    python -m src.cli summarize       # bảng tổng hợp có cột "Chấm tay"

Thứ tự A/B/C xáo riêng cho từng câu hỏi, nên người chấm không đoán được "B luôn là GraphRAG".
Nhiều người chấm: `grade-blind --grader <tên> [--sample N]` tạo cham_ABC_<tên>.csv cột grade để trống, cùng
khoá A/B/C (N câu chia đều theo loại câu nếu có --sample). Dòng nào có từ hai người chấm thì grade-merge tính độ
đồng thuận (ghi thêm vào dong_thuan.csv); dòng chấm lệch ghi ra lech.csv và chưa được tính điểm cho tới khi nhóm
thống nhất và sửa các file cho khớp.

Điểm chỉ gắn với đúng câu trả lời đã chấm: chạy lại pipeline ra câu trả lời khác thì điểm cũ của lượt đó bị bỏ
(file cũ được sao lưu thành *.cu_<thời điểm>.* trước khi ghi đè).

File đọc vào chịu được kiểu Excel tiếng Việt hay lưu: dấu ; thay dấu phẩy, bảng mã Windows-1258, "0,5".
"""
import csv
import io
import random
import re
import shutil
import string
import unicodedata
from datetime import datetime
from itertools import combinations
from pathlib import Path

from src import config
from src.text import nfc

GRADE_VALUES = {"đúng": 1.0, "dung": 1.0, "1": 1.0, "1.0": 1.0, "một phần": 0.5, "mot phan": 0.5, "0.5": 0.5,
                "sai": 0.0, "0": 0.0, "0.0": 0.0}
GRADE_WORDS = {1.0: "đúng", 0.5: "một phần", 0.0: "sai"}
MANUAL_FILE = "manual_grading.csv"
BLIND_DIR = "cham_tay"
BLIND_FILE = "cham_ABC.csv"
KEY_FILE = "khoa_ABC.csv"
DISAGREE_FILE = "lech.csv"
AGREEMENT_FILE = "dong_thuan.csv"
MANUAL_COLUMNS = ["question_id", "type", "method", "question", "ground_truth", "answer", "grade", "note"]
BLIND_COLUMNS = ["question_id", "type", "question", "ground_truth", "label", "answer", "grade"]


def parse_grade(value) -> float | None:
    """'Đúng', ' một  phần ', '0,5', '1' … → 1 / 0.5 / 0. Giá trị không nhận ra → None."""
    text = " ".join(nfc(value).strip().lower().split()).replace(",", ".")
    return GRADE_VALUES.get(text)


def read_table(path) -> list[dict]:
    """Đọc CSV kể cả khi Excel đã lưu lại theo kiểu Việt Nam (dấu ; hoặc tab, bảng mã Windows-1258)."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1258", errors="replace")
    text = nfc(text)
    header = text.split("\n", 1)[0]
    delimiter = max(",;\t", key=header.count)
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    return [{(k or "").strip(): (v or "") for k, v in record.items()} for record in reader]


def read_marks(path, key_fields=("question_id", "method")) -> tuple[dict, list]:
    """→ ({khoá: {"grade": điểm hoặc None, "note": ghi chú}}, [(số dòng, giá trị grade không đọc được)]).
    Dòng chỉ có ghi chú (VD "câu hỏi lỗi", để trống grade) vẫn được giữ."""
    marks, bad = {}, []
    for line, record in enumerate(read_table(path), start=2):
        raw = record.get("grade", "").strip()
        note = record.get("note", "").strip()
        value = parse_grade(raw) if raw else None
        if raw and value is None:
            bad.append((line, raw))
        if value is not None or note:
            marks[tuple(record.get(f, "").strip() for f in key_fields)] = {"grade": value, "note": note}
    return marks, bad


def load_grades(path) -> dict:
    """(question_id, method) → điểm 1 / 0.5 / 0. Ô trống hoặc giá trị lạ bị bỏ qua (xem read_marks để biết ô lạ)."""
    marks, _ = read_marks(path)
    return {key: m["grade"] for key, m in marks.items() if m["grade"] is not None}


def _answer(row: dict) -> str:
    return row.get("answer") or row.get("error") or ""


def _same_text(a, b) -> bool:
    """So câu trả lời bỏ qua khác biệt khoảng trắng / xuống dòng / kiểu dấu (Excel hay đổi mấy thứ này)."""
    return " ".join(nfc(a or "").split()) == " ".join(nfc(b or "").split())


def _answers(path, key_fields=("question_id", "method")) -> dict:
    """Khoá → câu trả lời ghi trong file chấm (chỉ các dòng có cột answer)."""
    return {tuple(r.get(f, "").strip() for f in key_fields): r["answer"] for r in read_table(path) if "answer" in r}


def backup(path) -> Path:
    """Chép file sang <tên>.cu_<thời điểm><đuôi> cạnh nó, trả về đường dẫn bản sao."""
    path = Path(path)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    target, n = path.with_name(f"{path.stem}.cu_{stamp}{path.suffix}"), 1
    while target.exists():  # hai lần sao lưu trong cùng một giây
        n += 1
        target = path.with_name(f"{path.stem}.cu_{stamp}-{n}{path.suffix}")
    shutil.copy2(path, target)
    return target


def _grade_word(value) -> str:
    return "" if value is None else GRADE_WORDS.get(value, str(value))


def export_manual_grading(rows: list[dict], directory=None, marks: dict | None = None,
                          report: dict | None = None) -> Path:
    """CSV để chấm tay (có BOM nên Excel không lỗi dấu). Điểm và ghi chú đã có trong file cũ được giữ lại nếu câu
    trả lời không đổi; câu trả lời đã khác (chạy lại pipeline) thì bỏ điểm, giữ ghi chú. `marks` (nếu truyền) thay
    hẳn điểm/ghi chú của các khoá nó chứa — dùng khi ghép điểm từ file A/B/C.
    Lần xuất làm mất điểm đã chấm (câu trả lời đổi, hoặc lượt đó không còn trong rows) → sao lưu file cũ trước.
    `report` (nếu truyền) nhận: changed, removed (số điểm bị bỏ) và backup (đường dẫn bản sao hoặc None)."""
    path = Path(directory or config.RESULTS_DIR) / MANUAL_FILE
    previous = read_marks(path)[0] if path.exists() else {}
    old_answers = _answers(path) if path.exists() else {}
    current = {(row["question_id"], row["method"]): _answer(row) for row in rows}
    graded = [k for k, m in previous.items() if m["grade"] is not None]
    changed = [k for k in graded
               if k in current and k in old_answers and not _same_text(old_answers[k], current[k])]
    removed = [k for k in graded if k not in current]
    for k in changed:
        previous[k] = {"grade": None, "note": previous[k]["note"]}
    saved = backup(path) if changed or removed else None
    if report is not None:
        report.update(changed=len(changed), removed=len(removed), backup=saved)
    previous.update(marks or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(MANUAL_COLUMNS)
        for row in rows:
            old = previous.get((row["question_id"], row["method"]), {})
            writer.writerow([row["question_id"], row.get("type"), row["method"], row["question"],
                             row.get("ground_truth"), _answer(row), _grade_word(old.get("grade")),
                             old.get("note", "")])
    return path


def _by_question(rows: list[dict]) -> dict:
    grouped = {}
    for row in rows:
        grouped.setdefault(row["question_id"], []).append(row)
    return grouped


def export_blind(rows: list[dict], directory=None, seed: int = 0, force: bool = False) -> tuple[Path, Path]:
    """File chấm không có tên phương pháp: mỗi câu hỏi 3 dòng liền nhau A/B/C, thứ tự xáo riêng từng câu
    (cố định theo seed). Điểm đã chấm sẵn trong manual_grading.csv được điền sẵn vào."""
    results = Path(directory or config.RESULTS_DIR)
    folder = results / BLIND_DIR
    blind, key = folder / BLIND_FILE, folder / KEY_FILE
    if blind.exists() and not force:
        raise FileExistsError(f"{blind} đã có — không ghi đè để khỏi mất điểm đang chấm. Chạy grade-merge trước, "
                              "rồi dùng --force nếu thật sự muốn tạo lại.")
    manual = results / MANUAL_FILE
    previous = read_marks(manual)[0] if manual.exists() else {}
    old_answers = _answers(manual) if manual.exists() else {}
    folder.mkdir(parents=True, exist_ok=True)
    with blind.open("w", encoding="utf-8-sig", newline="") as fb, key.open("w", encoding="utf-8-sig", newline="") as fk:
        blind_writer, key_writer = csv.writer(fb), csv.writer(fk)
        blind_writer.writerow(BLIND_COLUMNS)
        key_writer.writerow(["question_id", "label", "method"])
        for qid, items in _by_question(rows).items():
            items = sorted(items, key=lambda r: r["method"])
            random.Random(f"{seed}:{qid}").shuffle(items)
            for label, row in zip(string.ascii_uppercase, items):
                old = previous.get((qid, row["method"]), {})
                if (qid, row["method"]) in old_answers and not _same_text(old_answers[(qid, row["method"])],
                                                                         _answer(row)):
                    old = {}  # điểm cũ chấm cho một câu trả lời khác
                blind_writer.writerow([qid, row.get("type"), row["question"], row.get("ground_truth"), label,
                                       _answer(row), _grade_word(old.get("grade"))])
                key_writer.writerow([qid, label, row["method"]])
    return blind, key


def _ascii_name(name: str) -> str:
    text = unicodedata.normalize("NFD", str(name).replace("đ", "d").replace("Đ", "D"))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_").lower()


def _sample_questions(qids: list[str], types: dict, n: int, seed: int) -> list[str]:
    """n câu chia theo tỉ lệ loại câu (làm tròn kiểu phần dư lớn nhất), giữ thứ tự gốc."""
    groups = {}
    for qid in qids:
        groups.setdefault(types.get(qid, ""), []).append(qid)
    quotas = {t: n * len(g) / len(qids) for t, g in groups.items()}
    counts = {t: int(q) for t, q in quotas.items()}
    for t in sorted(quotas, key=lambda t: -(quotas[t] - counts[t]))[:n - sum(counts.values())]:
        counts[t] += 1
    rng = random.Random(f"{seed}:mau")
    chosen = {qid for t, g in sorted(groups.items()) for qid in rng.sample(g, counts[t])}
    return [qid for qid in qids if qid in chosen]


def export_blind_copy(rows: list[dict], grader: str, directory=None, sample: int | None = None, seed: int = 0,
                      force: bool = False) -> tuple[Path, list[str]]:
    """File chấm TRỐNG cho một người chấm nữa: cham_ABC_<tên>.csv, cùng khoá A/B/C với file chính (để đo độ đồng
    thuận), cột grade để trống. sample = N → chỉ N câu, chia theo tỉ lệ loại câu (cố định theo seed)."""
    folder = Path(directory or config.RESULTS_DIR) / BLIND_DIR
    key_path = folder / KEY_FILE
    if not key_path.exists():
        raise FileNotFoundError(f"Không thấy {key_path} — chạy `python -m src.cli grade-blind` trước")
    name = _ascii_name(grader)
    if not name:
        raise ValueError("Tên người chấm phải có chữ hoặc số")
    path = folder / f"cham_ABC_{name}.csv"
    if path.exists() and not force:
        raise FileExistsError(f"{path} đã có — không ghi đè để khỏi mất điểm đang chấm (dùng --force nếu chắc chắn).")
    key = [(r["question_id"].strip(), r["label"].strip(), r["method"].strip()) for r in read_table(key_path)]
    by_key = {(row["question_id"], row["method"]): row for row in rows}
    qids = list(dict.fromkeys(qid for qid, _, _ in key))
    if sample and sample < len(qids):
        types = {row["question_id"]: row.get("type", "") for row in rows}
        qids = _sample_questions(qids, types, sample, seed)
    wanted = set(qids)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(BLIND_COLUMNS)
        for qid, label, method in key:
            row = by_key.get((qid, method))
            if qid in wanted and row is not None:
                writer.writerow([qid, row.get("type"), row["question"], row.get("ground_truth"), label, _answer(row), ""])
    return path, qids


def _kappa(pairs: list[tuple]) -> float | None:
    """Cohen's kappa cho hai người chấm trên cùng các dòng (None nếu không xác định, VD cả hai chỉ cho một mức)."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    levels = {v for pair in pairs for v in pair}
    expected = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in levels)
    return None if expected == 1 else round((observed - expected) / (1 - expected), 3)


def merge_blind(rows: list[dict], directory=None) -> dict:
    """Ghép điểm từ mọi file cham_*.csv về manual_grading.csv (theo khoá A/B/C → phương pháp).
    manual_grading.csv được ghi lại hoàn toàn theo các file A/B/C. Trả về báo cáo để in."""
    results = Path(directory or config.RESULTS_DIR)
    folder = results / BLIND_DIR
    key_path = folder / KEY_FILE
    if not key_path.exists():
        raise FileNotFoundError(f"Không thấy {key_path} — chạy `python -m src.cli grade-blind` trước")
    key = {(r["question_id"].strip(), r["label"].strip()): r["method"].strip() for r in read_table(key_path)}
    files = sorted(p for p in folder.glob("cham_*.csv"))
    if not files:
        raise FileNotFoundError(f"Không thấy file cham_*.csv nào trong {folder}")

    current = {(row["question_id"], row["method"]): _answer(row) for row in rows}
    per_file, bad, unknown, texts, stale = {}, [], [], {}, []
    for path in files:
        marks, problems = read_marks(path, ("question_id", "label"))
        records = {(r.get("question_id", "").strip(), r.get("label", "").strip()): r for r in read_table(path)}
        bad += [(path.name, line, value) for line, value in problems]
        unknown += [(path.name, k) for k in marks if k not in key]
        kept = {}
        for k, m in marks.items():
            if k not in key:
                continue
            record = records.get(k, {})
            if m["grade"] is not None and "answer" in record and not _same_text(record["answer"],
                                                                                 current.get((k[0], key[k]))):
                stale.append((path.name, k))  # điểm chấm cho câu trả lời cũ, trước khi chạy lại pipeline
                continue
            kept[k] = m
        per_file[path.name] = kept
        for k, record in records.items():
            texts.setdefault(k, record)

    final, disagreements = {}, []
    for k, method in key.items():
        entries = [(name, marks[k]) for name, marks in per_file.items() if k in marks]
        graded = [(name, m["grade"]) for name, m in entries if m["grade"] is not None]
        notes = " | ".join(dict.fromkeys(m["note"] for _, m in entries if m["note"]))
        values = {g for _, g in graded}
        if len(values) > 1:
            disagreements.append((k, entries))
            grade = None
        else:
            grade = values.pop() if values else None
        final[(k[0], method)] = {"grade": grade, "note": notes}

    manual = results / MANUAL_FILE
    before = load_grades(manual) if manual.exists() else {}
    replaced = sum(1 for k, v in before.items() if final.get(k, {}).get("grade") != v)
    export_manual_grading(rows, results, final)

    lech = folder / DISAGREE_FILE
    names = list(per_file)
    if disagreements:
        with lech.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["question_id", "label", "type", "question", "ground_truth", "answer"]
                            + [f"grade ({name})" for name in names])
            for (qid, label), entries in disagreements:
                record, got = texts.get((qid, label), {}), dict(entries)
                writer.writerow([qid, label, record.get("type", ""), record.get("question", ""),
                                 record.get("ground_truth", ""), record.get("answer", "")]
                                + [_grade_word(got.get(name, {}).get("grade")) for name in names])
    elif lech.exists():
        lech.unlink()

    agreement = []
    for a, b in combinations(names, 2):
        pairs = [(per_file[a][k]["grade"], per_file[b][k]["grade"]) for k in per_file[a]
                 if k in per_file[b] and per_file[a][k]["grade"] is not None and per_file[b][k]["grade"] is not None]
        if pairs:
            agreement.append({"files": (a, b), "n": len(pairs),
                              "agree": round(sum(x == y for x, y in pairs) / len(pairs), 3), "kappa": _kappa(pairs)})

    if agreement:
        log = folder / AGREEMENT_FILE
        new = not log.exists()
        with log.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["thoi_diem", "file_1", "file_2", "so_luot_chung", "giong_nhau", "kappa"])
            stamp = f"{datetime.now():%Y-%m-%d %H:%M}"
            for item in agreement:
                writer.writerow([stamp, *item["files"], item["n"], item["agree"], item["kappa"]])

    graded_keys = {k for k, m in final.items() if m["grade"] is not None}
    by_method = {}
    for (_, method) in graded_keys:
        by_method[method] = by_method.get(method, 0) + 1
    incomplete = sorted({qid for qid, _ in graded_keys
                         if any((qid, m) not in graded_keys for (q, _), m in key.items() if q == qid)})
    return {"files": {name: sum(m["grade"] is not None for m in marks.values()) for name, marks in per_file.items()},
            "graded": len(graded_keys), "total": len(key), "by_method": by_method,
            "disagreements": len(disagreements), "disagree_file": lech if disagreements else None,
            "agreement": agreement, "bad": bad, "unknown": unknown, "incomplete": incomplete, "replaced": replaced,
            "stale": stale}
