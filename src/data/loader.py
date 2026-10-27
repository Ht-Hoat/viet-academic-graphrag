"""Đọc tài liệu (PDF / .txt / .md) và làm sạch văn bản theo từng trang.

Các bước làm sạch, theo thứ tự:
  1. Chuẩn hoá Unicode NFC, bỏ ký tự vô hình (soft hyphen, zero-width), gộp khoảng trắng.
  2. Bỏ header/footer: dòng ở đầu/cuối trang lặp lại ở nhiều trang (tên tạp chí, số trang...).
  3. Nối các dòng bị PDF cắt giữa câu thành đoạn văn liền mạch.
  4. Bỏ phần "Tài liệu tham khảo" ở cuối bài (toàn tên bài báo, làm nhiễu truy hồi và đồ thị).
  5. Bỏ trang gần trống.
Đồng thời kiểm tra chất lượng: PDF scan (không có lớp chữ), lỗi font cũ (TCVN3/VNI), không phải tiếng Việt.
"""
import json
import re
from collections import Counter
from pathlib import Path

from src import config
from src.text import nfc

SUPPORTED = (".pdf", ".txt", ".md")
VIETNAMESE_CHARS = set("ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ")
# Ký tự hay xuất hiện khi văn bản TCVN3 bị đọc nhầm ("Häc m¸y"); hầu như không có trong văn bản Unicode chuẩn
LEGACY_FONT_CHARS = set("¸µ¶·¹¨©ª«¬®")
REFERENCE_HEADINGS = re.compile(
    r"^\s*(\d+\.?\s*)?(danh mục\s+)?(tài liệu tham khảo|references|bibliography)\s*:?\s*$", re.IGNORECASE)
PAGE_NUMBER = re.compile(r"^\W*((trang|page)\s*)?\d{1,4}(\s*/\s*\d{1,4})?\W*$", re.IGNORECASE)
LIST_ITEM = re.compile(r"^(\W|\d+[.)]|[a-zđ][.)]\s)", re.IGNORECASE)
INVISIBLE = dict.fromkeys(map(ord, "­​‌‍﻿"), None)

ISSUE_LABELS = {
    "no_text": "không có lớp chữ (có thể là PDF scan)",
    "legacy_font": "lỗi font cũ TCVN3/VNI (chữ bị vỡ dấu)",
    "low_vietnamese": "ít dấu tiếng Việt (lỗi font hoặc tài liệu tiếng nước ngoài)",
    "unreadable": "không đọc được file",
}


# ===== Đọc file =====
def read_pages(path: Path) -> list[str]:
    """Văn bản thô của từng trang. File .txt/.md: tách trang theo ký tự \\f, không có thì cả file là 1 trang."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            import pymupdf
        except ImportError as exc:
            raise RuntimeError("Đọc PDF cần PyMuPDF: pip install \"pymupdf<2\"") from exc
        with pymupdf.open(path) as doc:
            return [page.get_text() for page in doc]
    return path.read_text(encoding="utf-8", errors="replace").split("\f")


# ===== Làm sạch =====
def normalize_text(text: str) -> str:
    text = nfc(text).translate(INVISIBLE)
    text = text.replace(" ", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"[ \t]+", " ", text)
    return "\n".join(line.strip() for line in text.split("\n"))


def _line_signature(line: str) -> str:
    """Dạng so khớp của một dòng: bỏ chữ số để "Trang 3" và "Trang 4" được coi là cùng một header."""
    return re.sub(r"\d+", "#", line.lower()).strip()


def remove_headers_footers(pages: list[list[str]], ratio: float | None = None, edge: int = 2) -> list[list[str]]:
    """Bỏ dòng nằm trong `edge` dòng đầu/cuối trang nếu cùng dạng đó lặp ở ≥ ratio số trang; bỏ dòng chỉ có số trang."""
    ratio = config.HEADER_FOOTER_RATIO if ratio is None else ratio

    def edge_positions(lines):  # vị trí `edge` dòng có chữ đầu tiên và cuối cùng (bỏ qua dòng trống)
        filled = [i for i, line in enumerate(lines) if line]
        return set(filled[:edge] + filled[-edge:])

    edges = [edge_positions(lines) for lines in pages]
    repeated = set()
    if len(pages) >= 3:
        counts = Counter()
        for lines, positions in zip(pages, edges):
            counts.update({_line_signature(lines[i]) for i in positions})
        repeated = {sig for sig, n in counts.items() if n >= max(2, ratio * len(pages))}

    return [[line for i, line in enumerate(lines)
             if not (i in positions and (_line_signature(line) in repeated or PAGE_NUMBER.match(line)))]
            for lines, positions in zip(pages, edges)]


def join_lines(lines: list[str]) -> str:
    """Nối dòng bị cắt giữa câu; giữ xuống dòng ở cuối câu, trước gạch đầu dòng và ở dòng trống (ranh giới đoạn)."""
    paragraphs, current = [], ""
    for line in lines:
        if not line:
            if current:
                paragraphs.append(current)
            current = ""
            continue
        if not current:
            current = line
        elif current.endswith("-") and line[:1].isalpha():
            current += line                      # "pre-" + "training" → "pre-training"
        elif current[-1] in ".!?:;" or LIST_ITEM.match(line):
            paragraphs.append(current)
            current = line
        else:
            current += " " + line
    if current:
        paragraphs.append(current)
    return "\n".join(paragraphs)


def cut_references(pages: list[str]) -> list[str]:
    """Cắt từ tiêu đề "Tài liệu tham khảo" cuối cùng (nằm ở nửa sau tài liệu) tới hết."""
    total = sum(len(p) for p in pages)
    position = 0
    found = None
    for page_index, text in enumerate(pages):
        offset = 0
        for line in text.split("\n"):
            if REFERENCE_HEADINGS.match(line) and position + offset >= total * 0.5:
                found = (page_index, offset)
            offset += len(line) + 1
        position += len(text)
    if found is None:
        return pages
    page_index, offset = found
    return pages[:page_index] + [pages[page_index][:offset].rstrip()] + [""] * (len(pages) - page_index - 1)


def clean_pages(raw_pages: list[str], cut_refs: bool | None = None) -> list[dict]:
    """Văn bản thô từng trang → [{page, text}] đã làm sạch (số trang tính từ 1, trang gần trống bị bỏ)."""
    cut_refs = config.CUT_REFERENCES if cut_refs is None else cut_refs
    lines = remove_headers_footers([normalize_text(text).split("\n") for text in raw_pages])
    texts = [join_lines(page) for page in lines]
    if cut_refs:
        texts = cut_references(texts)
    return [{"page": i, "text": text} for i, text in enumerate(texts, 1) if len(text) >= config.MIN_PAGE_CHARS]


# ===== Kiểm tra chất lượng =====
def check_quality(text: str) -> list[str]:
    letters = [ch for ch in text.lower() if ch.isalpha()]
    if len(letters) < 200:
        return ["no_text"]
    issues = []
    if sum(ch in LEGACY_FONT_CHARS for ch in text) / len(letters) > 0.01:
        issues.append("legacy_font")
    if sum(ch in VIETNAMESE_CHARS for ch in letters) / len(letters) < 0.03:
        issues.append("low_vietnamese")
    return issues


def load_document(path) -> dict:
    path = Path(path)
    try:
        raw = read_pages(path)
    except Exception as exc:  # file hỏng, thiếu thư viện... → ghi nhận lỗi, không dừng cả kho
        return {"source": path.name, "path": str(path), "pages": [], "pages_total": 0, "pages_kept": 0,
                "chars": 0, "issues": ["unreadable"], "error": str(exc)}
    pages = clean_pages(raw)
    text = "\n".join(p["text"] for p in pages)
    return {"source": path.name, "path": str(path), "pages": pages, "pages_total": len(raw),
            "pages_kept": len(pages), "chars": len(text), "issues": check_quality(text)}


def list_documents(directory) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Không có thư mục {directory}")
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in SUPPORTED and not p.stem.upper().startswith("README"))


def load_corpus(directory, keep_bad: bool = False, progress: bool = True) -> tuple[list[dict], list[dict]]:
    """Đọc + làm sạch cả thư mục. Trả (tài liệu dùng được, báo cáo từng file). keep_bad=True giữ cả file có lỗi."""
    paths = list_documents(directory)
    if progress:
        from tqdm import tqdm

        paths = tqdm(paths, desc="Đọc tài liệu")
    docs, report = [], []
    for path in paths:
        doc = load_document(path)
        usable = keep_bad or not doc["issues"]
        report.append({k: v for k, v in doc.items() if k != "pages"} | {"used": usable})
        if usable and doc["pages"]:
            docs.append(doc)
    return docs, report


def corpus_summary(report: list[dict], chunks: list | None = None) -> dict:
    used = [r for r in report if r["used"]]
    summary = {
        "documents": len(report),
        "documents_used": len(used),
        "documents_skipped": len(report) - len(used),
        "pages_total": sum(r["pages_total"] for r in used),
        "pages_kept": sum(r["pages_kept"] for r in used),
        "characters": sum(r["chars"] for r in used),
    }
    if chunks is not None:
        summary["chunks"] = len(chunks)
    return summary


def save_pages(docs: list[dict], path=None) -> Path:
    path = Path(path or config.PAGES_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for doc in docs:
            for page in doc["pages"]:
                f.write(json.dumps({"source": doc["source"], **page}, ensure_ascii=False) + "\n")
    return path
