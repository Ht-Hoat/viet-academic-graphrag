"""Chấm tay: đọc điểm kiểu Excel tiếng Việt, file A/B/C không lộ tên phương pháp, ghép điểm và độ đồng thuận."""
import csv
import unicodedata

import pytest

from src import config
from src.cli import main
from src.evaluation import grading
from src.evaluation.runner import save_rows

METHODS = ["Naive RAG", "RAG + Re-ranking", "GraphRAG"]


def _rows(n_questions=4):
    return [{"question_id": f"q{i}", "type": "single-hop", "method": m, "question": f"Câu {i}?",
             "ground_truth": f"đáp án {i}", "answer": f"trả lời {i} của {m}"}
            for i in range(1, n_questions + 1) for m in METHODS]


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write(path, records, columns=grading.BLIND_COLUMNS):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(records)


def _fill(records, key, grades: dict):
    """grades: {(question_id, phương pháp thật): điểm} — đổi sang A/B/C bằng khoá trước khi ghi."""
    out = []
    for r in records:
        r = dict(r)
        method = key[(r["question_id"], r["label"])]
        if (r["question_id"], method) in grades:
            r["grade"] = grades[(r["question_id"], method)]
        out.append(r)
    return out


def _cp1258(text: str) -> bytes:
    """Mã hoá như Excel lưu "CSV" thường trên Windows tiếng Việt: nguyên âm có sẵn + dấu thanh tổ hợp."""
    out = []
    for ch in text:
        try:
            out.append(ch.encode("cp1258"))
        except UnicodeEncodeError:
            base, *marks = unicodedata.normalize("NFD", ch)
            tones = [m for m in marks if m in "̣̀́̃̉"]
            rest = [m for m in marks if m not in tones]
            out.append((unicodedata.normalize("NFC", base + "".join(rest)) + "".join(tones)).encode("cp1258"))
    return b"".join(out)


def test_doc_diem_nhieu_cach_viet():
    assert grading.parse_grade("Đúng") == 1.0 and grading.parse_grade(" một  phần ") == 0.5
    assert grading.parse_grade("0,5") == 0.5 and grading.parse_grade("1") == 1.0 and grading.parse_grade("SAI") == 0.0
    assert grading.parse_grade(unicodedata.normalize("NFD", "một phần")) == 0.5  # bộ gõ dấu kiểu tổ hợp
    assert grading.parse_grade("dugn") is None and grading.parse_grade("") is None


def test_doc_csv_excel_kieu_viet_nam(tmp_path):
    path = tmp_path / "m.csv"
    path.write_bytes(_cp1258("question_id;method;grade;note\r\nq1;GraphRAG;một phần;thiếu ý\r\nq2;GraphRAG;0,5;\r\n"
                             "q3;GraphRAG;dugn;\r\nq4;GraphRAG;;câu hỏi lỗi\r\n"))
    marks, bad = grading.read_marks(path)
    assert marks[("q1", "GraphRAG")] == {"grade": 0.5, "note": "thiếu ý"}
    assert marks[("q2", "GraphRAG")]["grade"] == 0.5
    assert marks[("q4", "GraphRAG")] == {"grade": None, "note": "câu hỏi lỗi"}  # chỉ có ghi chú vẫn giữ
    assert bad == [(4, "dugn")]
    assert grading.load_grades(path) == {("q1", "GraphRAG"): 0.5, ("q2", "GraphRAG"): 0.5}


def test_xuat_lai_giu_ca_ghi_chu(tmp_path):
    rows = _rows(1)
    path = grading.export_manual_grading(rows, tmp_path)
    records = _read(path)
    records[0].update(grade="sai", note="bịa")
    records[1].update(note="câu hỏi lỗi")
    _write(path, records, grading.MANUAL_COLUMNS)
    grading.export_manual_grading(rows, tmp_path)
    again = _read(path)
    assert (again[0]["grade"], again[0]["note"]) == ("sai", "bịa") and again[1]["note"] == "câu hỏi lỗi"


def test_file_abc_khong_lo_ten_phuong_phap(tmp_path):
    rows = _rows(6)
    blind, key = grading.export_blind(rows, tmp_path)
    records, keys = _read(blind), _read(key)
    assert list(records[0]) == grading.BLIND_COLUMNS and len(records) == len(keys) == 18
    assert "method" not in records[0]  # file chấm chỉ có nhãn A/B/C (câu trả lời giả ở đây có chứa tên để dò khớp)
    for qid in {r["question_id"] for r in rows}:
        assert [r["label"] for r in records if r["question_id"] == qid] == ["A", "B", "C"]
        assert sorted(k["method"] for k in keys if k["question_id"] == qid) == sorted(METHODS)
    assert len({k["method"] for k in keys if k["label"] == "A"}) > 1  # A không phải lúc nào cũng cùng một phương pháp
    for r in records:
        method = next(k["method"] for k in keys if (k["question_id"], k["label"]) == (r["question_id"], r["label"]))
        assert r["answer"].endswith(method)  # dòng chấm khớp đúng câu trả lời của phương pháp trong khoá
    with pytest.raises(FileExistsError):
        grading.export_blind(rows, tmp_path)
    grading.export_blind(rows, tmp_path, force=True)
    assert _read(key) == keys  # cùng seed → cùng thứ tự


def test_file_abc_dien_san_diem_da_cham(tmp_path):
    rows = _rows(1)
    path = grading.export_manual_grading(rows, tmp_path)
    records = _read(path)
    records[2].update(grade="đúng")
    _write(path, records, grading.MANUAL_COLUMNS)
    blind, key = grading.export_blind(rows, tmp_path)
    label = next(k["label"] for k in _read(key) if k["method"] == records[2]["method"])
    filled = next(r for r in _read(blind) if r["label"] == label)
    assert filled["grade"] == "đúng" and "note" not in filled


def test_ghep_diem_hai_nguoi_cham(tmp_path):
    rows = _rows(4)
    blind, key = grading.export_blind(rows, tmp_path)
    labels = {(k["question_id"], k["label"]): k["method"] for k in _read(key)}
    empty = _read(blind)
    first = {(f"q{i}", m): "đúng" for i in (1, 2, 3) for m in METHODS}
    first[("q1", "GraphRAG")] = "sai"
    second = {("q1", m): "đúng" for m in METHODS} | {("q2", m): "đúng" for m in METHODS} | {("q4", "GraphRAG"): "abc"}
    _write(blind, _fill(empty, labels, first))
    _write(blind.with_name("cham_ABC_lan.csv"), _fill(empty, labels, second))

    report = grading.merge_blind(rows, tmp_path)
    assert report["files"] == {"cham_ABC.csv": 9, "cham_ABC_lan.csv": 6}
    assert report["disagreements"] == 1 and report["graded"] == 8  # q1 GraphRAG lệch nên chưa tính
    assert report["incomplete"] == ["q1"]  # q1 còn thiếu điểm GraphRAG; q4 chưa ai chấm nên không tính là dở dang
    (bad,) = report["bad"]
    assert bad[0] == "cham_ABC_lan.csv" and bad[1] in (11, 12, 13) and bad[2] == "abc"  # một dòng của q4
    (agreement,) = report["agreement"]
    assert agreement["n"] == 6 and agreement["agree"] == pytest.approx(5 / 6, abs=1e-3)
    grades = grading.load_grades(tmp_path / grading.MANUAL_FILE)
    assert ("q1", "GraphRAG") not in grades and grades[("q3", "Naive RAG")] == 1.0 and len(grades) == 8
    lech = _read(tmp_path / grading.BLIND_DIR / grading.DISAGREE_FILE)
    assert len(lech) == 1 and lech[0]["question_id"] == "q1"
    assert lech[0]["grade (cham_ABC.csv)"] == "sai" and lech[0]["grade (cham_ABC_lan.csv)"] == "đúng"

    # nhóm thống nhất "sai" → sửa file thứ hai cho khớp, ghép lại: hết lệch, file lech.csv được xoá
    second[("q1", "GraphRAG")] = "sai"
    _write(blind.with_name("cham_ABC_lan.csv"), _fill(empty, labels, second))
    report = grading.merge_blind(rows, tmp_path)
    assert report["disagreements"] == 0 and report["incomplete"] == [] and report["graded"] == 9
    assert not (tmp_path / grading.BLIND_DIR / grading.DISAGREE_FILE).exists()


def test_xuat_lai_bo_diem_khi_cau_tra_loi_doi(tmp_path):
    rows = _rows(1)
    path = grading.export_manual_grading(rows, tmp_path)
    records = _read(path)
    for r in records:
        r["grade"] = "đúng"
    records[0]["note"] = "đủ ý"
    _write(path, records, grading.MANUAL_COLUMNS)

    rows[0] = dict(rows[0], answer="câu trả lời mới sau khi chạy lại")
    rows[1] = dict(rows[1], answer=rows[1]["answer"] + " \n")  # chỉ khác khoảng trắng → vẫn là câu trả lời cũ
    report = {}
    grading.export_manual_grading(rows, tmp_path, report=report)
    again = _read(path)
    assert (again[0]["grade"], again[0]["note"]) == ("", "đủ ý") and again[1]["grade"] == again[2]["grade"] == "đúng"
    assert report["changed"] == 1 and report["removed"] == 0
    assert grading.load_grades(report["backup"])[("q1", METHODS[0])] == 1.0  # bản sao lưu còn điểm cũ

    # chạy lại chỉ một phương pháp: điểm của lượt không còn trong lần chạy mới cũng được sao lưu trước khi mất
    report = {}
    grading.export_manual_grading(rows[1:2], tmp_path, report=report)
    assert report["changed"] == 0 and report["removed"] == 1 and report["backup"].exists()
    # không mất điểm nào thì không sao lưu
    report = {}
    grading.export_manual_grading(rows[1:2], tmp_path, report=report)
    assert report["backup"] is None


def test_file_abc_khong_dien_diem_cua_cau_tra_loi_cu(tmp_path):
    rows = _rows(1)
    path = grading.export_manual_grading(rows, tmp_path)
    records = _read(path)
    for r in records:
        r["grade"] = "đúng"
    _write(path, records, grading.MANUAL_COLUMNS)
    rows[2] = dict(rows[2], answer="câu trả lời mới")
    blind, key = grading.export_blind(rows, tmp_path)
    label = next(k["label"] for k in _read(key) if k["method"] == rows[2]["method"])
    assert {r["label"]: r["grade"] for r in _read(blind)}[label] == ""
    assert sorted(r["grade"] for r in _read(blind)) == ["", "đúng", "đúng"]


def test_ghep_bo_diem_cua_cau_tra_loi_cu(tmp_path):
    rows = _rows(2)
    blind, key = grading.export_blind(rows, tmp_path)
    labels = {(k["question_id"], k["label"]): k["method"] for k in _read(key)}
    _write(blind, _fill(_read(blind), labels, {(r["question_id"], r["method"]): "đúng" for r in rows}))
    rows[0] = dict(rows[0], answer="câu trả lời mới")  # chạy lại pipeline sau khi đã chấm
    report = grading.merge_blind(rows, tmp_path)
    assert report["stale"] == [("cham_ABC.csv", next(k for k, m in labels.items() if k[0] == "q1" and m == METHODS[0]))]
    grades = grading.load_grades(tmp_path / grading.MANUAL_FILE)
    assert len(grades) == 5 and ("q1", METHODS[0]) not in grades


def test_file_cham_trong_cho_nguoi_thu_hai(tmp_path):
    rows = [dict(r, type="multi-hop" if r["question_id"] in ("q5", "q6") else "single-hop") for r in _rows(6)]
    with pytest.raises(FileNotFoundError, match="grade-blind"):
        grading.export_blind_copy(rows, "lan", tmp_path)
    blind, key = grading.export_blind(rows, tmp_path)
    path, qids = grading.export_blind_copy(rows, "Lân Đức", tmp_path, sample=3)
    assert path.name == "cham_ABC_lan_duc.csv" and len(qids) == 3
    assert sum(q in ("q5", "q6") for q in qids) == 1  # 3 câu chia theo tỉ lệ 4 single : 2 multi
    records = _read(path)
    assert list(records[0]) == grading.BLIND_COLUMNS and len(records) == 9 and all(r["grade"] == "" for r in records)
    main_file = {(r["question_id"], r["label"]): r["answer"] for r in _read(blind)}
    assert all(main_file[(r["question_id"], r["label"])] == r["answer"] for r in records)  # cùng khoá A/B/C
    with pytest.raises(FileExistsError):
        grading.export_blind_copy(rows, "Lân Đức", tmp_path, sample=3)
    assert grading.export_blind_copy(rows, "Lân Đức", tmp_path, sample=3, force=True)[1] == qids  # cố định theo seed

    labels = {(k["question_id"], k["label"]): k["method"] for k in _read(key)}
    everything = {(r["question_id"], r["method"]): "đúng" for r in rows}
    _write(blind, _fill(_read(blind), labels, everything))
    _write(path, _fill(records, labels, everything))
    report = grading.merge_blind(rows, tmp_path)
    assert report["agreement"][0]["n"] == 9 and report["graded"] == 18
    log = _read(tmp_path / grading.BLIND_DIR / grading.AGREEMENT_FILE)
    assert len(log) == 1 and log[0]["file_2"] == "cham_ABC_lan_duc.csv" and log[0]["so_luot_chung"] == "9"
    grading.merge_blind(rows, tmp_path)
    assert len(_read(tmp_path / grading.BLIND_DIR / grading.AGREEMENT_FILE)) == 2  # mỗi lần ghép ghi thêm một dòng


def test_kappa():
    assert grading._kappa([(1.0, 1.0), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]) == 0.0
    assert grading._kappa([(1.0, 1.0), (0.0, 0.0)]) == 1.0
    assert grading._kappa([(1.0, 1.0)]) is None


def test_lenh_cham_tay_tu_dau_den_cuoi(capsys):
    rows = _rows(2)
    save_rows(rows)
    with pytest.raises(SystemExit, match="grade-blind"):
        main(["grade-merge"])
    main(["grade-blind"])
    with pytest.raises(SystemExit, match="không ghi đè"):
        main(["grade-blind"])
    folder = config.RESULTS_DIR / grading.BLIND_DIR
    records = _read(folder / grading.BLIND_FILE)
    for r in records:
        r["grade"] = "đúng" if r["label"] != "C" else "0,5"
    records[0]["grade"] = "dugn"
    _write(folder / grading.BLIND_FILE, records)
    capsys.readouterr()
    main(["grade-merge"])
    out = capsys.readouterr().out
    assert "Đã ghép 5/6" in out and "CẢNH BÁO: 1 ô" in out and "chưa đủ A/B/C" in out
    main(["summarize"])
    out = capsys.readouterr().out
    assert "5 lượt đã chấm tay" in out and "CẢNH BÁO" not in out

    with pytest.raises(SystemExit, match="--grader"):
        main(["grade-blind", "--sample", "1"])
    main(["grade-blind", "--grader", "lan", "--sample", "1"])
    assert "1 câu × 3" in capsys.readouterr().out and (folder / "cham_ABC_lan.csv").exists()
