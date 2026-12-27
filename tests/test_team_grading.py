"""Chia file chấm cho nhiều người và ghép lại."""
import pytest
from openpyxl import load_workbook

from src.evaluation.team_grading import assign, compare, make_files, merge_files, summarize


def _rows():
    return [{"question_id": f"q{i}", "question": "?", "ground_truth": "x", "method": m,
             "answer": "=giống nhau" if m in ("M1", "M2") else f"khác {i}"} for i in range(8) for m in ("M1", "M2", "M3")]


def _fill(path, grade):
    book = load_workbook(path)
    for row in book["Chấm điểm"].iter_rows(min_row=2):
        row[5].value = grade(row[0].value, row[4].value)
    book.save(path)


def test_chia_deu_va_cham_cheo():
    parts = assign([f"q{i}" for i in range(8)], graders=4, overlap=1)
    assert [len(p) for p in parts] == [3] * 4 and {q for p in parts for q in p} == {f"q{i}" for i in range(8)}


def test_giau_ten_gop_cau_giong_va_ghep_diem(tmp_path):
    report = make_files(_rows(), tmp_path, graders=2, overlap=1)
    assert [(n, lines) for _, n, lines in report] == [(5, 10)] * 2
    text = str(list(load_workbook(report[0][0])["Chấm điểm"].values))
    assert "M1" not in text and "=giống nhau" in text
    with pytest.raises(FileExistsError):
        make_files(_rows(), tmp_path, graders=2)
    _fill(report[0][0], lambda q, a: "đúng" if "giống" in a else "sai")
    assert merge_files(tmp_path)["missing"] == {"cham_nguoi_2.xlsx": 10}
    _fill(report[1][0], lambda q, a: "đúng" if "giống" in a else "một phần")
    merged = merge_files(tmp_path)
    assert merged["grades"][("q0", "M1")] == merged["grades"][("q0", "M2")] == 1.0
    assert any(v == 0.25 for v in merged["grades"].values())  # sai + một phần → trung bình
    assert merged["pairs"] == 4 and len(merged["conflicts"]) == 2 and merged["agreement"] == 0.5


def test_tong_hop_co_trong_so_va_bo_cau_thieu_diem():
    grades = {("a", "M1"): 1.0, ("a", "M2"): 0.0, ("c", "M1"): 0.5, ("c", "M2"): 0.5, ("d", "M1"): 1.0}
    groups = {"moi": ["a"], "doi_dap_an": [], "mau_30_cau_cu": ["c", "d"]}
    types = {"a": "multi-hop", "c": "single-hop", "d": "single-hop", "e": "single-hop"}  # 1 câu cũ chấm được / 3 câu
    result = summarize(grades, groups, types)
    assert result["questions"] == ["a", "c"] and result["weight"] == {"a": 1, "c": 3}
    assert result["table"]["M1"]["all"] == 0.625 and result["table"]["M2"]["all"] == 0.375
    c = compare(grades, result, "M1", "M2", rounds=200)
    assert c["diff"] == 0.25 and (c["win"], c["lose"]) == (1, 0)


def test_blind_cluster_labels(tmp_path):
    rows = _rows()
    rows[0]["answer"] += " [C123]"
    report = make_files(rows, tmp_path, graders=2, overlap=1)
    for path, n, lines in report:
        assert lines == 2 * n
        assert "[C123]" not in str(list(load_workbook(path)["Chấm điểm"].values))
    assert rows[0]["answer"].endswith("[C123]")


def test_linear_kappa():
    from src.evaluation.team_grading import weighted_kappa

    assert weighted_kappa([]) is None
    assert weighted_kappa([(1, 1)]) is None
    assert weighted_kappa([(0, 0), (1, 1)]) == 1
    assert weighted_kappa([(0, 0), (1, 0.5)]) == 0.5
