"""Đọc + làm sạch tài liệu và chia chunk."""
import unicodedata

from src import config
from src.data.chunker import Chunk, chunk_documents, chunk_id_for, load_chunks, save_chunks, split_text, to_chunk
from src.data.loader import (check_quality, clean_pages, cut_references, join_lines, load_corpus, load_document,
                             normalize_text, remove_headers_footers)

TOPICS = ["PhoBERT", "VnCoreNLP", "ViT5", "UIT-ViQuAD", "BARTpho"]


def _page(i: int, topic: str) -> str:
    return (f"Tạp chí Tin học và Điều khiển, Tập 36, Số 2\n"
            f"Chương {i} giới thiệu {topic} và vai trò của nó trong xử lý ngôn ngữ tiếng Việt. Phần này\n"
            f"trình bày kiến trúc, dữ liệu huấn luyện và kết quả thực nghiệm của {topic}.\n"
            f"- Ưu điểm chính của {topic}\n- Hạn chế của {topic}\n"
            f"Trang {i}")


def test_normalize_text_chuan_hoa_nfc_va_bo_ky_tu_vo_hinh():
    text = normalize_text(unicodedata.normalize("NFD", "Tiếng Việt​  có   dấu­"))
    assert text == "Tiếng Việt có dấu"
    assert unicodedata.is_normalized("NFC", text)


def test_bo_header_footer_va_so_trang():
    pages = [normalize_text(_page(i, t)).split("\n") for i, t in enumerate(TOPICS, 1)]
    cleaned = remove_headers_footers(pages)
    for lines, topic in zip(cleaned, TOPICS):
        text = "\n".join(lines)
        assert "Tạp chí" not in text and "Trang" not in text
        assert f"giới thiệu {topic}" in text and f"Hạn chế của {topic}" in text


def test_it_trang_thi_khong_doan_header():
    pages = [["Tiêu đề", "Nội dung A"], ["Tiêu đề", "Nội dung B"]]
    assert remove_headers_footers(pages) == pages


def test_noi_dong_bi_cat_giua_cau_giu_gach_dau_dong():
    text = join_lines(["Mô hình PhoBERT được", "huấn luyện trên dữ liệu lớn.", "- Ý thứ nhất", "- Ý thứ hai",
                       "", "Đoạn mới về pre-", "training."])
    assert text == ("Mô hình PhoBERT được huấn luyện trên dữ liệu lớn.\n- Ý thứ nhất\n- Ý thứ hai\n"
                    "Đoạn mới về pre-training.")


def test_cat_phan_tai_lieu_tham_khao_o_cuoi():
    pages = ["Nội dung chính " * 20, "Kết luận của bài.\nTài liệu tham khảo\n[1] Nguyen D.Q. PhoBERT."]
    cut = cut_references(pages)
    assert "Kết luận của bài." in cut[1] and "PhoBERT" not in cut[1]
    # Tiêu đề nằm ở nửa đầu tài liệu (VD trong mục lục) thì không cắt
    early = ["Mục lục\nTài liệu tham khảo\n" + "Nội dung " * 50]
    assert cut_references(early) == early


def test_clean_pages_bo_trang_gan_trong_va_danh_so_trang_tu_1():
    pages = clean_pages(["Bìa", _page(2, "PhoBERT"), _page(3, "ViT5"), _page(4, "VnCoreNLP")])
    assert [p["page"] for p in pages] == [2, 3, 4]


def test_check_quality():
    good = "Mô hình ngôn ngữ tiếng Việt được huấn luyện trên kho dữ liệu lớn. " * 10
    assert check_quality(good) == []
    assert check_quality("ít chữ") == ["no_text"]
    assert "legacy_font" in check_quality("Häc m¸y vµ øng dông trong thùc tÕ " * 20)
    assert "low_vietnamese" in check_quality("Machine learning is a field of study in AI. " * 20)


def test_load_corpus_bo_readme_va_bao_cao_file_loi(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "README.md").write_text("Không phải tài liệu", encoding="utf-8")
    (folder / "a.txt").write_text("\f".join(_page(i, t) for i, t in enumerate(TOPICS, 1)), encoding="utf-8")
    (folder / "english.txt").write_text("Machine learning is a field of study in AI. " * 30, encoding="utf-8")
    (folder / "hong.pdf").write_bytes(b"khong phai pdf")
    docs, report = load_corpus(folder, progress=False)
    by_name = {row["source"]: row for row in report}
    assert set(by_name) == {"a.txt", "english.txt", "hong.pdf"}
    assert [d["source"] for d in docs] == ["a.txt"]
    assert by_name["a.txt"]["pages_kept"] == 5 and by_name["a.txt"]["used"]
    assert by_name["english.txt"]["issues"] == ["low_vietnamese"] and not by_name["english.txt"]["used"]
    assert by_name["hong.pdf"]["issues"] == ["unreadable"]


def test_load_document_kho_mau_sach():
    doc = load_document(config.SAMPLE_DIR / "02_phobert.txt")
    assert doc["issues"] == [] and doc["pages_kept"] == 1 and "RDRSegmenter" in doc["pages"][0]["text"]


# ===== Chunking =====
def test_split_text_ton_trong_kich_thuoc_va_co_overlap():
    text = " ".join(f"Câu số {i} nói về mô hình ngôn ngữ tiếng Việt." for i in range(60))
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 5
    assert all(0 < len(c) <= 200 for c in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.split()[0] in previous  # chunk sau mở đầu bằng phần đuôi của chunk trước
    assert split_text("   ") == []
    assert split_text("ngắn", size=200) == ["ngắn"]


def test_split_text_cat_cung_khi_khong_co_ranh_gioi():
    chunks = split_text("x" * 450, size=200, overlap=0)
    assert [len(c) for c in chunks] == [200, 200, 50]


def test_chunk_id_khong_doi_theo_cach_go_dau():
    nfc = "Xử lý ngôn ngữ tiếng Việt"
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd and chunk_id_for(nfc, "a.pdf", 1) == chunk_id_for(nfd, "a.pdf", 1)
    assert chunk_id_for(nfc, "a.pdf", 1) != chunk_id_for(nfc, "a.pdf", 2)


def test_chunk_documents_bo_chunk_trung_va_luu_doc_lai():
    docs = [{"source": "a.pdf", "pages": [{"page": 1, "text": "Nội dung giống nhau."},
                                          {"page": 1, "text": "Nội dung giống nhau."},
                                          {"page": 2, "text": "Trang hai."}]}]
    chunks = chunk_documents(docs)
    assert [(c.page, c.text) for c in chunks] == [(1, "Nội dung giống nhau."), (2, "Trang hai.")]
    save_chunks(chunks)
    assert load_chunks() == chunks


def test_to_chunk_nhan_nhieu_dang():
    chunk = Chunk("x1", "abc", "a.pdf", 3)
    assert to_chunk(chunk) is chunk
    assert to_chunk({"chunk_id": "x1", "text": "abc", "source": "a.pdf", "page": 3}) == chunk
    assert to_chunk({"id": "x1", "text": "abc", "source": "a.pdf", "page": 3}) == chunk
    generated = to_chunk({"text": unicodedata.normalize("NFD", "Việt"), "source": "a.pdf", "page": 1})
    assert generated.text == "Việt" and generated.id == chunk_id_for("Việt", "a.pdf", 1)
