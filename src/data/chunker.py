"""Chia văn bản đã làm sạch thành chunk — đơn vị dùng chung cho cả 3 pipeline.

Cắt "đệ quy": ưu tiên ranh giới tự nhiên (đoạn → dòng → câu → mệnh đề → từ), giữ phần chồng lấn
(overlap) để thông tin nằm ở ranh giới không bị mất. Mỗi chunk thuộc đúng một trang nên trích dẫn được trang.

chunk_id băm từ (source|page|text đã NFC): cùng một đoạn văn luôn ra cùng id dù đi qua pipeline nào,
nên chunk lấy qua vector search và chunk lấy qua đồ thị khử trùng được với nhau.
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src import config
from src.text import nfc

SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int | None = None


def chunk_id_for(text: str, source, page) -> str:
    return hashlib.sha1(f"{source}|{page}|{nfc(text)}".encode("utf-8")).hexdigest()[:16]


def source_label(source, page=None) -> str:
    """Nhãn trích dẫn hiển thị cho người dùng, VD "phobert.pdf — trang 3"."""
    name = Path(str(source)).name
    return f"{name} — trang {page}" if page not in (None, "") else name


def to_chunk(obj) -> Chunk:
    """Nhận Chunk hoặc dict {text, source, page[, chunk_id | id]} → Chunk (text luôn ở dạng NFC)."""
    if isinstance(obj, Chunk):
        return obj
    text = nfc(obj.get("text") or obj.get("page_content") or "")
    meta = obj.get("metadata") or obj
    source = str(meta.get("source", "?"))
    page = meta.get("page")
    chunk_id = obj.get("chunk_id") or obj.get("id") or chunk_id_for(text, source, page)
    return Chunk(str(chunk_id), text, source, page)


def chunk_to_dict(chunk: Chunk) -> dict:
    row = asdict(chunk)
    row["chunk_id"] = row.pop("id")
    return row


# ===== Cắt văn bản =====
def _pieces(text: str, size: int, separators: tuple) -> list[str]:
    """Tách text thành các mảnh ≤ size theo separator thô nhất còn dùng được; mảnh quá dài thì tách tiếp."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        parts = text.split(sep)
        pieces = []
        for j, part in enumerate(parts):
            piece = part + (sep if j < len(parts) - 1 else "")
            if not piece:
                continue
            pieces.extend(_pieces(piece, size, separators[i + 1:]) if len(piece) > size else [piece])
        return pieces
    return [text[i:i + size] for i in range(0, len(text), size)]  # không còn ranh giới nào → cắt cứng


def _tail(text: str, overlap: int) -> str:
    """overlap ký tự cuối, bắt đầu ở đầu một từ để chunk sau không mở đầu bằng nửa chữ."""
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1:] if 0 <= space < len(tail) - 1 else tail


def split_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    text = nfc(text).strip()
    if not text:
        return []
    chunks, current = [], ""
    for piece in _pieces(text, size, SEPARATORS):
        if current and len(current) + len(piece) > size:
            chunks.append(current.strip())
            tail = _tail(current, overlap)
            current = tail if len(tail) + len(piece) <= size else ""
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


def chunk_documents(documents: list[dict], size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    """documents: [{source, pages: [{page, text}]}] (output của loader) → danh sách Chunk, đã bỏ chunk trùng."""
    chunks, seen = [], set()
    for doc in documents:
        for page in doc["pages"]:
            for piece in split_text(page["text"], size, overlap):
                chunk = Chunk(chunk_id_for(piece, doc["source"], page["page"]), piece, doc["source"], page["page"])
                if chunk.id not in seen:
                    seen.add(chunk.id)
                    chunks.append(chunk)
    return chunks


# ===== Đọc / ghi =====
def save_chunks(chunks: list, path=None) -> Path:
    path = Path(path or config.CHUNKS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in map(to_chunk, chunks):
            f.write(json.dumps(chunk_to_dict(chunk), ensure_ascii=False) + "\n")
    return path


def load_chunks(path=None) -> list[Chunk]:
    path = Path(path or config.CHUNKS_FILE)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path} — chạy `python -m src.cli prepare` trước")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [to_chunk(json.loads(line)) for line in lines if line.strip()]
