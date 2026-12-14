"""Đồ thị dựng bằng luật (không LLM) và chấm đồ thị bằng nhãn người gán."""
import json

import pytest

from src import config
from src.cli import main
from src.data.chunker import Chunk
from src.evaluation import kg_eval
from src.graph.rule_extract import extract_text, heading_words, is_technical


def triples(text, **kw):
    return {tuple(r) for r in extract_text(text, **kw)["relations"]}


def test_luat_nhan_ten_ky_thuat_va_bo_chu_in_hoa_cua_tieu_de():
    headings = heading_words(["tin tức tin giả tin nhắn", "QUAN hệ quan trọng quan sát quan điểm", "BERT bert"])
    assert "tin" in headings and "quan" in headings and "bert" not in headings
    assert all(is_technical(t, headings) for t in ["CNN", "PhoBERT", "F1-score", "Word2vec", "SST-2", "BERT"])
    assert not any(is_technical(t, headings) for t in ["TIN", "QUAN", "S1", "H.T", "ISBN", "Kết"])


def test_luat_trich_thuc_the_va_quan_he_tu_mau_cau():
    text = "PhoBERT do VinAI Research phát triển, dựa trên RoBERTa và được dùng cho bài toán nhận dạng thực thể."
    result = extract_text(text)
    assert dict(map(tuple, result["entities"])) == {"PhoBERT": "METHOD", "VinAI Research": "ORG",
                                                    "RoBERTa": "METHOD", "nhận dạng thực thể": "TASK"}
    assert {("VinAI Research", "đề_xuất", "PhoBERT"), ("PhoBERT", "sử_dụng", "RoBERTa"),
            ("PhoBERT", "giải_quyết", "nhận dạng thực thể")} <= triples(text)


def test_luat_gop_viet_tat_trong_ngoac_va_liet_ke():
    assert triples("LSTM (Long Short Term Memory) là một mạng cải tiến của RNN.") == {("LSTM", "cải_tiến", "RNN")}
    assert triples("Chúng tôi so sánh PhoBERT với BERT và FastText.") == {("PhoBERT", "so_sánh_với", "BERT"),
                                                                       ("PhoBERT", "so_sánh_với", "FastText")}
    names = [e[0] for e in extract_text("Dùng Support Vector Machine (SVM), Naive Bayes (NB).")["entities"]]
    assert names == ["Support Vector Machine", "Naive Bayes"]


def test_luat_ten_nguoi_to_chuc_va_dong_xuat_hien():
    text = "Nguyễn Lê Minh làm việc tại Trường Đại học Bách khoa Hà Nội."
    assert dict(map(tuple, extract_text(text)["entities"])) == {"Nguyễn Lê Minh": "PERSON",
                                                                "Trường Đại học Bách khoa Hà Nội": "ORG"}
    assert triples(text) == {("Nguyễn Lê Minh", "thuộc_về", "Trường Đại học Bách khoa Hà Nội")}
    assert triples("Kết quả của CNN cho thấy LDA") == {("CNN", "liên_quan_đến", "LDA")}
    assert triples("Kết quả của CNN cho thấy LDA", cooccurrence=False) == set()
    assert extract_text("Hội thảo tổ chức tại Hà Nội.")["entities"] == []


def _write(path, header, rows, sep=","):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([sep.join(header)] + [sep.join(r) for r in rows]) + "\n", encoding="utf-8-sig")


def test_doc_nhan_chuan_hoa_ten_loai_va_dao_chieu_quan_he(tmp_path):
    folder = tmp_path / "nguoi_1"
    _write(folder / "thuc_the.csv", ["doan_id", "ten", "loai"],
           [["d01", "mô hình PhoBERT", "method"], ["d01", "VinAI Research", "ORG"], ["d99", "X", "TOOL"]], sep=";")
    _write(folder / "quan_he.csv", ["doan_id", "nguon", "quan_he", "dich"],
           [["d01", "PhoBERT", "được phát triển bởi", "VinAI Research"], ["d01", "PhoBERT", "sử dụng", "RoBERTa"]])
    labels = kg_eval.load_annotations(folder, {"d01"})
    assert labels["entities"] == {("d01", "phobert", "METHOD"), ("d01", "vinairesearch", "ORG")}
    assert labels["relations"] == {("d01", "vinairesearch", "đề_xuất", "phobert"),
                                   ("d01", "phobert", "sử_dụng", "roberta")}
    assert labels["display"]["vinairesearch"] == "vinai research"
    assert any("d99" in issue for issue in labels["issues"])
    assert any("roberta" in issue for issue in labels["issues"])  # đích quan hệ chưa có trong bảng thực thể


def test_so_khop_bo_qua_dau_cach_bi_mat_trong_pdf(tmp_path):
    folder = tmp_path / "chung"
    _write(folder / "thuc_the.csv", ["doan_id", "ten", "loai"], [["d01", "kho ngữ liệu", "DATASET"]])
    _write(folder / "quan_he.csv", ["doan_id", "nguon", "quan_he", "dich"],
           [["d01", "viVerbNet", "sử_dụng", "kho ngữ liệu"]])
    gold = kg_eval.load_annotations(folder, {"d01"})
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({"entities": {"kho ngữliệu": {"type": "DATASET", "chunk_ids": ["c1"]}},
                                 "relations": [{"source": "vivervnet", "type": "sử_dụng", "target": "kho ngữliệu",
                                                "chunk_ids": ["c1"]}]}, ensure_ascii=False), encoding="utf-8")
    pred = kg_eval.graph_labels(graph, [{"doan_id": "d01", "chunk_id": "c1"}])
    assert kg_eval.score(pred, gold)["entity_strict"]["f1"] == 1.0  # "kho ngữliệu" (dính chữ) khớp "kho ngữ liệu"
    assert kg_eval.score(pred, gold)["relation_strict"]["tp"] == 0  # "vivervnet" sai chính tả thật → vẫn không khớp
    rows = kg_eval.error_rows("x", pred, gold)
    assert any(r["kieu"] == "thiếu" and r["noi_dung"] == "viverbnet | sử_dụng | kho ngữ liệu" for r in rows)


def test_doan_tu_chon_gan_chunk_va_chi_tinh_ten_nam_trong_doan(tmp_path):
    pages = [{"source": "a.pdf", "page": 1, "text": "Mở đầu nói về CNN.\nPhoBERT dựa trên RoBERTa và dùng cho NER."},
             {"source": "a.pdf", "page": 2, "text": "Kết luận về LSTM."}]
    chunks = [Chunk("c1", "Mở đầu nói về CNN. PhoBERT dựa trên", "a.pdf", 1),
              Chunk("c2", "PhoBERT dựa trên RoBERTa và dùng cho NER.", "a.pdf", 1),
              Chunk("c3", "Kết luận về LSTM.", "a.pdf", 2)]
    passages = [{"doan_id": "d01", "nguon": "a.pdf", "trang": "1", "van_ban": "PhoBERT dựa trên RoBERTa và dùng cho NER."},
                {"doan_id": "d02", "nguon": "a.pdf", "trang": "1", "van_ban": "không có trong tài liệu"}]
    located, problems = kg_eval.locate_passages(passages, pages, chunks)
    assert [(p["doan_id"], p["chunk_ids"]) for p in located] == [("d01", ["c1", "c2"])]
    assert problems and problems[0].startswith("d02")
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({
        "entities": {"cnn": {"name": "CNN", "type": "METHOD", "chunk_ids": ["c1"]},
                     "phobert": {"name": "PhoBERT", "type": "METHOD", "chunk_ids": ["c1", "c2"]},
                     "roberta": {"name": "RoBERTa", "type": "METHOD", "chunk_ids": ["c2"]},
                     "lstm": {"name": "LSTM", "type": "METHOD", "chunk_ids": ["c3"]}},
        "relations": [{"source": "phobert", "type": "sử_dụng", "target": "roberta", "chunk_ids": ["c2"]},
                      {"source": "cnn", "type": "liên_quan_đến", "target": "phobert", "chunk_ids": ["c1"]}]},
        ensure_ascii=False), encoding="utf-8")
    pred = kg_eval.graph_labels(graph, located)
    # CNN nằm trong chunk c1 nhưng ngoài đoạn → không tính; LSTM ở chunk khác → không tính
    assert pred["entities"] == {("d01", "phobert", "METHOD"), ("d01", "roberta", "METHOD")}
    assert pred["relations"] == {("d01", "phobert", "sử_dụng", "roberta")}


def test_cham_diem_cac_muc_do_khop():
    gold = {"entities": {("d1", "phobert", "METHOD"), ("d1", "roberta", "METHOD")},
            "relations": {("d1", "phobert", "sử_dụng", "roberta")}, "issues": []}
    pred = {"entities": {("d1", "phobert", "METHOD"), ("d1", "roberta", "CONCEPT"), ("d1", "cnn", "METHOD")},
            "relations": {("d1", "roberta", "liên_quan_đến", "phobert")}, "issues": []}
    result = kg_eval.score(pred, gold)
    assert result["entity_strict"] == {"precision": 0.333, "recall": 0.5, "f1": 0.4, "tp": 1, "pred": 3, "gold": 2}
    assert result["entity_name"]["recall"] == 1.0
    assert result["relation_strict"]["f1"] == 0.0 and result["relation_explicit"]["pred"] == 0
    assert result["relation_pair"]["f1"] == 1.0  # đúng cặp, sai nhãn và chiều
    assert result["by_entity_type"]["METHOD"]["recall"] == 0.5
    rows = kg_eval.error_rows("x", pred, gold)
    assert {"he_thong": "x", "doan_id": "d1", "loai": "thực thể", "kieu": "thừa", "noi_dung": "cnn | METHOD"} in rows


def test_chon_doan_trai_deu_tai_lieu_va_khong_ghi_de_nhan(tmp_path):
    prose = "Mô hình PhoBERT được dùng cho bài toán phân loại văn bản tiếng Việt với kết quả tốt. " * 5
    chunks = [Chunk(f"{s}{i}", prose, f"{s}.pdf", i) for s in "abc" for i in range(4)]
    chunks.append(Chunk("bang", "1 2 3 4 5 6 7 8 9 " * 40, "a.pdf", 9))
    passages = kg_eval.sample_passages(chunks, n=5, seed=1)
    assert len(passages) == 5 and {p["nguon"] for p in passages[:3]} == {"a.pdf", "b.pdf", "c.pdf"}
    assert "bang" not in {p["chunk_id"] for p in passages}
    assert passages == kg_eval.sample_passages(chunks, n=5, seed=1)
    kg_eval.write_annotation_files(passages, tmp_path)
    assert [p["doan_id"] for p in kg_eval.load_passages(tmp_path)] == ["d01", "d02", "d03", "d04", "d05"]
    _write(tmp_path / "nguoi_1" / "thuc_the.csv", ["doan_id", "ten", "loai"], [["d01", "PhoBERT", "METHOD"]])
    with pytest.raises(FileExistsError):
        kg_eval.write_annotation_files(passages, tmp_path)


def test_xuat_van_ban_sach_va_khung_tu_chon_doan(capsys):
    main(["prepare", "--sample"])
    main(["kg-export"])
    gold = config.KG_GOLD_DIR
    files = sorted(p.name for p in (gold / kg_eval.TEXTS_DIR).iterdir())
    assert "README.md" in files and "02_phobert.md" in files and len(files) == 8  # 7 tài liệu mẫu + README
    phobert = (gold / kg_eval.TEXTS_DIR / "02_phobert.md").read_text(encoding="utf-8")
    assert "## Trang 1" in phobert and "PhoBERT" in phobert
    template = gold / kg_eval.MANUAL_PASSAGES_FILE
    text = template.read_text(encoding="utf-8")
    assert text.count("\n## d") == 9 and "nguon: 02_phobert.txt" in text  # 7 mục + 2 mục cho tài liệu dài nhất
    assert not kg_eval._has_pasted_text(template)
    template.write_text(text.replace("---\n\n---", "---\nPhoBERT dựa trên RoBERTa.\n---", 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="không ghi đè"):
        main(["kg-export"])
    main(["kg-export", "--force"])
    assert not kg_eval._has_pasted_text(template)


def test_doc_va_kiem_tra_doan_tu_chon(tmp_path):
    pages = [{"source": "a.pdf", "page": 1, "text": "Mở đầu.\nPhoBERT dựa trên RoBERTa.\nPhoBERT được dùng cho NER."},
             {"source": "a.pdf", "page": 2, "text": "Câu ở trang hai. Câu khác."}]
    template = tmp_path / "doan.md"
    template.write_text("# Khung\n\n## d01\nnguon: a.pdf\ntrang: 1\n<!-- ghi chú -->\n---\nPhoBERT dựa trên RoBERTa.\n"
                        "PhoBERT được dùng   cho NER.\n---\n\n## d02\nnguon: a.pdf\ntrang: 1\n---\nCâu ở trang hai.\n---\n\n"
                        "## d03\nnguon: a.pdf\ntrang: \n---\n\n---\n\n## d04\nnguon: b.pdf\ntrang: 1\n---\nchép sai\n---\n",
                        encoding="utf-8")
    passages = kg_eval.parse_manual_passages(template)
    assert [p["doan_id"] for p in passages] == ["d01", "d02", "d04"]  # d03 chưa dán → bỏ
    assert passages[0]["van_ban"] == "PhoBERT dựa trên RoBERTa. PhoBERT được dùng cho NER."
    problems = kg_eval.check_manual_passages(passages, pages)
    assert any(p.startswith("d02: đoạn bắt đầu ở trang 2") for p in problems)
    assert any(p.startswith("d04: không có tài liệu") for p in problems)
    assert not any(p.startswith("d01") and "nguyên văn" in p for p in problems)
    assert any(p.startswith("d01: dài") for p in problems)  # quá ngắn so với 600 ký tự
    lowercase = [{"doan_id": "d05", "nguon": "a.pdf", "trang": "1", "van_ban": "dựa trên RoBERTa."}]
    assert any("chữ thường" in p for p in kg_eval.check_manual_passages(lowercase, pages))
    # văn bản sạch bị dính chữ, đoạn đã tách cho dễ đọc: vẫn tính là chép nguyên văn
    glued = [{"source": "g.pdf", "page": 3, "text": "Kho ngữliệu được sửdụng trong VLSP."}]
    spaced = [{"doan_id": "d06", "nguon": "g.pdf", "trang": "3", "van_ban": "Kho ngữ liệu được sử dụng trong VLSP."}]
    assert not any("nguyên văn" in p or "trang" in p for p in kg_eval.check_manual_passages(spaced, glued))


def test_quy_trinh_cli_dung_do_thi_luat_va_cham_bang_nhan(capsys):
    main(["prepare", "--sample"])
    main(["build-graph", "--sample"])
    main(["build-graph", "--extractor", "rules"])
    rules = json.loads(config.RULES_GRAPH_FILE.read_text(encoding="utf-8"))
    assert rules["entities"]["phobert"]["type"] == "METHOD" and config.RULES_COMMUNITIES_FILE.exists()

    main(["kg-sample", "--n", "4"])
    passages = kg_eval.load_passages()
    first = passages[0]["doan_id"]
    for name in ("nguoi_1", "nguoi_2", "chung"):
        _write(config.KG_GOLD_DIR / name / "thuc_the.csv", ["doan_id", "ten", "loai"], [[first, "PhoBERT", "METHOD"]])
    capsys.readouterr()
    main(["kg-eval"])
    out = capsys.readouterr().out
    assert "Độ đồng thuận" in out and "Luật (không LLM)" in out and "LLM (gpt-4o-mini)" in out
    report = json.loads((config.RESULTS_DIR / "kg_eval" / "ket_qua.json").read_text(encoding="utf-8"))
    assert report["gold"] == "chung" and report["agreement"]["entity_strict"]["f1"] == 1.0
    assert set(report["systems"]) == {"LLM (gpt-4o-mini)", "Luật (không LLM)"}
    with pytest.raises(SystemExit, match="không ghi đè"):
        main(["kg-sample", "--n", "4"])
