"""Tiện ích xử lý chuỗi tiếng Việt dùng chung (chuẩn hoá NFC, tách từ đơn giản)."""
import re
import unicodedata

# Không đưa "ai" vào đây: nó vừa là từ để hỏi, vừa là một phần của tên thực thể ("Google AI")
STOPWORDS = {"là", "và", "của", "các", "những", "có", "không", "gì", "nào", "được", "trong", "cho", "với",
             "về", "như", "thế", "một", "này", "đó", "ở", "khi", "thì", "ra", "sao", "bao", "giờ", "đã",
             "đến", "từ", "theo", "bởi", "do", "hay", "hoặc", "cũng", "để", "mà", "nhau", "vào", "trên"}


def nfc(text) -> str:
    """Chuẩn hoá Unicode NFC: "ệ" luôn là 1 ký tự, nên so khớp chuỗi không phụ thuộc cách gõ dấu."""
    return unicodedata.normalize("NFC", str(text or ""))


def words(text) -> list[str]:
    return re.findall(r"\w+", nfc(text).lower())


def content_tokens(text) -> set[str]:
    """Các từ mang nghĩa (bỏ từ dừng, bỏ từ 1 ký tự)."""
    return {t for t in words(text) if len(t) > 1 and t not in STOPWORDS}


def phrase_text(text) -> str:
    """Chuỗi đã tách từ, có khoảng trắng hai đầu — để dò cụm từ khoá mà không khớp nhầm giữa từ."""
    return " " + " ".join(words(text)) + " "


def unique(items) -> list:
    """Bỏ trùng nhưng giữ thứ tự."""
    return list(dict.fromkeys(items))
