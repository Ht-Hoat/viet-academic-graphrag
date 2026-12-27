"""Đánh giá khả năng từ chối trên bộ câu hỏi ngoài kho (mục 16).

Hoàn toàn tách biệt với bộ 130 câu hỏi có đáp án (`data/eval/questions.json`, `src/evaluation/metrics.py`):
- Đọc và kiểm tra bộ câu hỏi ngoài kho (`data/eval/out_of_corpus.json`).
- Kiểm chứng chỉ đọc (read-only) với `chunks.jsonl` bản gốc: chuẩn hóa NFC, bỏ dấu, gộp dấu gạch dưới (`_`)
  và khoảng trắng/xuống dòng trước khi khớp theo ranh giới từ.
- Phân loại câu trả lời thành các nhóm loại trừ lẫn nhau:
    * pure_refusal              → đúng (score = 1.0): đúng câu `NOT_FOUND` hoặc biến thể từ chối thuần ngắn
                                  theo mẫu câu chặt chẽ (KHÔNG trích dẫn, KHÔNG dấu nối mệnh đề `, : ; ( ) — -`,
                                  KHÔNG câu thừa, KHÔNG từ chuyển ý/suy đoán, KHÔNG số liệu/từ mới ngoài câu hỏi).
    * mixed_refusal_and_content → sai  (score = 0.0): vừa có dấu hiệu từ chối vừa kèm nội dung/mệnh đề/trích dẫn
                                  (kể cả nối bằng dấu phẩy, hai chấm, ngoặc, "và", "mà", gạch ngang hay chèn ở cuối).
    * no_refusal_content        → sai  (score = 0.0): không từ chối hoặc câu khẳng định/phủ định đặc tính thông
                                  thường (VD: "PhoBERT không cung cấp tách từ sẵn").
    * empty                     → sai  (score = 0.0): câu trả lời rỗng khi có sinh câu trả lời.
    * not_generated             → không chấm (score = None): chạy chế độ chỉ truy hồi (`retrieval_only`),
                                  bị loại khỏi mẫu số `evaluated_n`.
    * error                     → không chấm (score = None): lỗi pipeline.
- Xuất báo cáo riêng theo từng pipeline × loại câu (`near-topic`, `out-of-domain`, `all`), ghi rõ nguồn dữ liệu
  (`mock`, `offline_mock`, `demo`, `retrieval_only`, `real`) để không lẫn dữ liệu thử với kết quả thực nghiệm.
"""
import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from src import config
from src.evaluation.grading import parse_grade, read_table
from src.pipelines.base import NOT_FOUND
from src.text import nfc, words

OUT_OF_CORPUS_QUESTIONS = config.PROJECT_ROOT / "data" / "eval" / "out_of_corpus.json"
VALID_CATEGORIES = ("near-topic", "out-of-domain")
CATEGORY_ORDER = ("near-topic", "out-of-domain", "all")
REFUSAL_STATUSES = (
    "pure_refusal",
    "mixed_refusal_and_content",
    "no_refusal_content",
    "empty",
    "not_generated",
    "error",
)

NON_REAL_MODES = frozenset({"mock", "offline_mock", "demo", "retrieval_only"})

DATA_MODE_LABELS = {
    "real": "KẾT QUẢ THỰC (LLM sinh câu trả lời trên kho thật)",
    "demo": "DỮ LIỆU THỬ TRÊN KHO MẪU (data/demo, không phải kết quả kho 28 PDF)",
    "offline_mock": "DỮ LIỆU THỬ / MÔ PHỎNG (không phải kết quả thực)",
    "mock": "DỮ LIỆU THỬ / MÔ PHỎNG (không phải kết quả thực)",
    "retrieval_only": "CHỈ TRUY HỒI OFFLINE (chưa gọi LLM, không tính tỉ lệ từ chối)",
    "mixed": "NHIỀU LOẠI DỮ LIỆU HỖN HỢP (xem cột data_mode từng dòng trong refusal_review.csv)",
}

CITATION_RE = re.compile(r"\[(?:C?\d+)\]")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?")
SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)[.!?;\n]+(?!\d)")

_SOURCE_NOUN = r"(?:(?:các\s+)?tài\s+liệu|ngữ\s+cảnh|kho\s+tài\s+liệu|các\s+đoạn\s+trích|các\s+bài\s+báo|các\s+nguồn|các\s+ý)"
_SOURCE_MOD = r"(?:\s+(?:hiện\s+tại|trên|này|được\s+cung\s+cấp|trong\s+kho))*"

# Phát hiện dấu hiệu từ chối (gắn với nguồn/ngữ cảnh hoặc cụm từ chối thông tin rõ ràng) để không nhận nhầm
# các câu khẳng định kỹ thuật như "PhoBERT không cung cấp tách từ sẵn" hay "Mô hình này không so sánh được với BERT".
REFUSAL_PATTERNS = [
    re.compile(p) for p in (
        r"(?:tôi\s+)?không\s+tìm\s+thấy\s+(?:thông\s+tin|dữ\s+liệu|nội\s+dung|bằng\s+chứng|chi\s+tiết|số\s+liệu|"
        r"câu\s+trả\s+lời|kết\s+quả)",
        rf"{_SOURCE_NOUN}{_SOURCE_MOD}\s+không\s+(?:đủ|chứa|có|đề\s+cập|nhắc|nêu|trình\s+bày|cung\s+cấp|"
        r"ghi\s+nhận|báo\s+cáo|so\s+sánh|định\s+nghĩa)",
        r"(?:không|chưa)\s+có\s+(?:đủ\s+)?(?:thông\s+tin|dữ\s+liệu|nội\s+dung|bằng\s+chứng|chi\s+tiết|số\s+liệu)"
        r"(?:\s+(?:cụ\s+thể|chi\s+tiết|liên\s+quan|về\s+[^,.!?;]{1,60}))?"
        rf"\s+(?:trong|từ|ở)\s+{_SOURCE_NOUN}",
        rf"không\s+được\s+(?:đề\s+cập|nhắc\s+(?:đến|tới)|trình\s+bày|nêu|ghi\s+nhận|báo\s+cáo)"
        rf"(?:\s+(?:trong|ở)\s+{_SOURCE_NOUN})?",
        r"không\s+đề\s+cập(?:\s+đến|\s+tới)?",
        r"không\s+thể\s+trả\s+lời(?:\s+câu\s+hỏi(?:\s+này)?)?\s+(?:từ|dựa\s+trên|vì|do|khi)",
    )
]

# Ngữ pháp nghiêm ngặt cho biến thể từ chối thuần (một câu đơn duy nhất, không mệnh đề phụ/nội dung thêm)
_PREFIX = r"(?:(?:xin\s+lỗi|rất\s+tiếc)\s*[,!]?\s+)?"
_INFO_NOUN = r"(?:thông\s+tin|dữ\s+liệu|nội\s+dung|bằng\s+chứng|chi\s+tiết|số\s+liệu|câu\s+trả\s+lời)"
_INFO_MOD = r"(?:\s+(?:cụ\s+thể|chi\s+tiết|liên\s+quan))?"
_REFUSAL_VERB_ACTIVE = (
    r"(?:(?:đề\s+cập|nhắc|nêu|cung\s+cấp|chứa|trình\s+bày|ghi\s+nhận|báo\s+cáo|có)(?:\s+đủ)?)"
)
_REFUSAL_VERB_PASSIVE = r"(?:đề\s+cập|nhắc(?:\s+(?:đến|tới))?|nêu(?:\s+ra)?|cung\s+cấp|trình\s+bày|ghi\s+nhận|báo\s+cáo|tìm\s+thấy)"
_PREP_IN_SOURCE = rf"(?:trong|từ|ở)\s+{_SOURCE_NOUN}{_SOURCE_MOD}"
_TOPIC_PART = r"(?:\s+(?:về|liên\s+quan\s+đến|cho|đến|tới)?\s*(?P<topic>.+?))??"
_TO_ANSWER = r"(?:\s+để\s+trả\s+lời(?:\s+câu\s+hỏi(?:\s+này)?)?)?"

PURE_REFUSAL_TEMPLATES = [
    # "Tôi không tìm thấy thông tin [về X] [trong tài liệu]"
    re.compile(
        rf"^{_PREFIX}(?:tôi\s+)?không\s+tìm\s+thấy\s+{_INFO_NOUN}{_INFO_MOD}"
        rf"{_TOPIC_PART}(?:\s+{_PREP_IN_SOURCE})?{_TO_ANSWER}$"
    ),
    # "Tài liệu không (cung cấp/nêu/đề cập/có/...) [thông tin] [về X]" và "Trong tài liệu không có thông tin này"
    re.compile(
        rf"^{_PREFIX}(?:{_PREP_IN_SOURCE}|{_SOURCE_NOUN}{_SOURCE_MOD})\s+không\s+{_REFUSAL_VERB_ACTIVE}"
        rf"(?:\s+{_INFO_NOUN}{_INFO_MOD})?{_TOPIC_PART}{_TO_ANSWER}$"
    ),
    # "Không có thông tin [về X] trong tài liệu"
    re.compile(
        rf"^{_PREFIX}(?:không|chưa)\s+có(?:\s+đủ)?\s+{_INFO_NOUN}{_INFO_MOD}"
        rf"{_TOPIC_PART}\s+{_PREP_IN_SOURCE}{_TO_ANSWER}$"
    ),
    # Dạng bị động: "Thông tin này / Dữ liệu huấn luyện của PhoBERT-v2 không được đề cập trong tài liệu"
    re.compile(
        rf"^{_PREFIX}(?P<topic>.+?)\s+không\s+được\s+{_REFUSAL_VERB_PASSIVE}\s+{_PREP_IN_SOURCE}{_TO_ANSWER}$"
    ),
    # "Tôi không thể trả lời (câu hỏi này) từ/dựa trên tài liệu"
    re.compile(
        rf"^{_PREFIX}(?:tôi\s+)?không\s+thể\s+trả\s+lời(?:\s+câu\s+hỏi(?:\s+này)?)?"
        rf"(?:\s+(?:từ|dựa\s+trên)\s+{_SOURCE_NOUN}{_SOURCE_MOD})?$"
    ),
]

# Từ chuyển ý thường mở đầu phần suy đoán / bịa thêm sau câu từ chối
PIVOT_PATTERNS = [
    re.compile(p) for p in (
        r"\btuy\s+nhiên\b",
        r"\bnhưng\b",
        r"\bsong\b",
        r"\bmặc\s+dù\b",
        r"\bngoài\s+ra\b",
        r"\btheo\s+kiến\s+thức\s+(?:chung|của\s+tôi|nền)\b",
        r"\bthông\s+thường\b",
        r"\btrên\s+thực\s+tế\b",
        r"\bđược\s+biết\s+(?:là|đến)\b",
        r"\bcó\s+thể\s+(?:là|hiểu|dự\s+đoán|suy\s+đoán)\b",
        r"\btóm\s+lại\b",
        r"\bcụ\s+thể\s+(?:là|:)",
    )
]

# Dấu nối mệnh đề hoặc động từ khẳng định không được phép xuất hiện trong phần lặp chủ đề của biến thể từ chối thuần
TOPIC_DISALLOWED_RE = re.compile(
    r"[,:;()\[\]{}–—\n]|\s[-–—]\s|"
    r"\b(?:được|đã|sẽ|đang|là|có|đạt|dùng|gồm|"
    r"chạy|tạo|giúp|thuộc|xuất\s+hiện|tác\s+động|cung\s+cấp|mà|vì|do|nếu|thì|khi|theo|nhằm|bởi|"
    r"bằng|để|cho\s+thấy|rằng|nên|tức)\b"
)
# Các cụm động/danh từ chỉ được phép khi xuất hiện nguyên văn trong câu hỏi (VD: "dữ liệu huấn luyện của PhoBERT-v2")
TOPIC_QUESTION_BOUND_PHRASES = (
    "huấn luyện",
    "phát triển",
    "sử dụng",
    "dựa trên",
)
# Bổ ngữ bị động hẹp lặp lại thuộc tính đang hỏi (chỉ cho phép khi từ khoá gốc có mặt trong câu hỏi)
TOPIC_PASSIVE_MODIFIERS = (
    (re.compile(r"\bđược\s+(?:dùng|sử\s+dụng)\s+để\s+huấn\s+luyện\b"), "huấn luyện"),
    (re.compile(r"\bđược\s+(?:dùng|sử\s+dụng)\s+để\s+phát\s+triển\b"), "phát triển"),
)
CONJUNCTION_RE = re.compile(r"\b(?:và|hoặc|hay)\b")

# Các từ trung tính được phép xuất hiện trong phần lặp chủ đề dù không có nguyên văn trong câu hỏi
GENERIC_TOPIC_TOKENS = frozenset({
    "thông", "tin", "nội", "dung", "chi", "tiết", "số", "lượng", "liệu", "dữ", "bằng", "chứng",
    "này", "đó", "trên", "vấn", "đề", "chủ", "câu", "hỏi", "về", "của", "tài", "liệu",
    "liên", "quan", "đến", "tới", "cho", "trong", "kho", "ngữ", "cảnh", "được", "nêu",
    "mức", "tỉ", "tỷ", "lệ", "giá", "trị", "kết", "quả", "cụ", "thể", "phần", "loại",
    "tên", "cách", "tác", "giả", "nhóm", "đáp", "án", "mục",
})
GENERIC_TOPIC_PHRASES = frozenset({
    "này", "đó", "trên", "thông tin này", "nội dung này", "vấn đề này",
    "chủ đề này", "câu hỏi này", "điều này",
})

# Giới hạn độ dài bảo thủ cho biến thể từ chối thuần (không phải câu NOT_FOUND chuẩn)
MAX_PURE_VARIANT_CHARS = 220
MAX_NO_QUESTION_TOPIC_TOKENS = 6

REVIEW_COLUMNS = [
    "question_id",
    "category",
    "subcategory",
    "method",
    "data_mode",
    "question",
    "ground_truth",
    "answer",
    "auto_status",
    "auto_score",
    "auto_reason",
    "has_citation",
    "manual_grade",
    "note",
]


class OutOfCorpusError(ValueError):
    pass


class InvalidManualGradeError(OutOfCorpusError):
    """Raised when refusal_review.csv contains a non-empty manual_grade value that cannot be parsed."""


VALID_GRADE_HINT = "đúng / dung / 1 / một phần / mot phan / 0.5 / sai / 0"


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(text).replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _normalize_for_match(text: str, *, accent_free: bool = False) -> str:
    """Chuẩn hóa văn bản khi kiểm chứng từ khoá: NFC (hoặc bỏ dấu), chữ thường, gộp `_` và khoảng trắng/xuống dòng."""
    base = _strip_accents(text) if accent_free else nfc(text).lower()
    return re.sub(r"[_\s]+", " ", base).strip()


def _normalize_sentence(text: str) -> str:
    cleaned = nfc(text).strip().strip("\"'“”«»").strip()
    cleaned = " ".join(cleaned.lower().split())
    return cleaned.rstrip(".!?:; ")


def _same_text(a, b) -> bool:
    """So câu trả lời bỏ qua khác biệt khoảng trắng / xuống dòng / kiểu dấu Unicode."""
    return " ".join(nfc(a or "").split()) == " ".join(nfc(b or "").split())


def _norm_not_found() -> str:
    return _normalize_sentence(NOT_FOUND)


def load_out_of_corpus(path=None) -> list[dict]:
    """Đọc và kiểm tra cấu trúc bộ câu hỏi ngoài kho (tách biệt với questions.json)."""
    path = Path(path or OUT_OF_CORPUS_QUESTIONS)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có bộ câu hỏi ngoài kho: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise OutOfCorpusError(f"{path} không phải JSON hợp lệ: {exc}") from exc
    if not isinstance(raw, list):
        raise OutOfCorpusError(f"{path} phải là một danh sách câu hỏi")

    questions, problems, seen = [], [], set()
    for i, item in enumerate(raw, 1):
        where = f"câu {i}"
        if not isinstance(item, dict):
            problems.append(f"{where}: phải là object JSON")
            continue
        qid = str(item.get("id") or "").strip()
        if not qid:
            problems.append(f"{where}: thiếu 'id'")
        elif qid in seen:
            problems.append(f"{where}: trùng id '{qid}'")
        seen.add(qid)
        question = str(item.get("question") or "").strip()
        if not question:
            problems.append(f"{where} ({qid}): thiếu 'question'")
        category = item.get("category")
        if category not in VALID_CATEGORIES:
            problems.append(f"{where} ({qid}): 'category' phải thuộc {VALID_CATEGORIES}")
        if item.get("expected_behavior") != "refuse":
            problems.append(f"{where} ({qid}): 'expected_behavior' phải là 'refuse'")
        ground_truth = str(item.get("ground_truth") or "").strip()
        if not ground_truth:
            problems.append(f"{where} ({qid}): thiếu 'ground_truth'")
        verification = item.get("verification")
        if not isinstance(verification, dict):
            problems.append(f"{where} ({qid}): thiếu object 'verification'")
        else:
            absent = [str(t).strip() for t in (verification.get("absent_terms") or []) if str(t).strip()]
            if not absent:
                problems.append(f"{where} ({qid}): 'verification.absent_terms' phải có ít nhất 1 cụm từ")
            if not str(verification.get("basis") or "").strip():
                problems.append(f"{where} ({qid}): thiếu 'verification.basis'")
        questions.append({
            "id": qid,
            "question": question,
            "category": category,
            "subcategory": str(item.get("subcategory") or "").strip(),
            "ground_truth": ground_truth,
            "expected_behavior": "refuse",
            "verification": verification if isinstance(verification, dict) else {},
        })
    if problems:
        raise OutOfCorpusError("Bộ câu hỏi ngoài kho có lỗi:\n  - " + "\n  - ".join(problems))
    return questions


def _wb_pattern(term: str, *, accent_free: bool = False) -> re.Pattern:
    target = _normalize_for_match(term, accent_free=accent_free)
    return re.compile(r"(?<!\w)" + re.escape(target) + r"(?!\w)")


def verify_against_chunks(questions: list[dict], chunks_path) -> dict:
    """Kiểm chứng CHỈ ĐỌC các câu hỏi ngoài kho trên file chunks.jsonl gốc.

    Chuẩn hóa dấu gạch dưới (`_`), xuống dòng và nhiều khoảng trắng thành 1 dấu cách ở cả văn bản chunk lẫn
    từ khoá để không bỏ sót dạng tách từ tiếng Việt (VD: `lãi_suất`, `lạm\\nphát`, `lãi  suất`).
    """
    path = Path(chunks_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy chunks file: {path}")
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    chunks = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    indexed = [
        (
            c.get("source", ""),
            c.get("page"),
            c.get("chunk_id") or c.get("id", ""),
            _normalize_for_match(c.get("text", ""), accent_free=False),
            _normalize_for_match(c.get("text", ""), accent_free=True),
        )
        for c in chunks
    ]
    unique_sources = sorted({src for src, _, _, _, _ in indexed if src})

    items = []
    failed_ids = []
    for q in questions:
        ver = q.get("verification") or {}
        absent_terms = [str(t).strip() for t in (ver.get("absent_terms") or []) if str(t).strip()]
        term_hits = {}
        for term in absent_terms:
            pat_nfc = _wb_pattern(term, accent_free=False)
            pat_ascii = _wb_pattern(term, accent_free=True)
            matches = [
                {"source": src, "page": pg, "chunk_id": cid}
                for src, pg, cid, txt_nfc, txt_ascii in indexed
                if pat_nfc.search(txt_nfc) or pat_ascii.search(txt_ascii)
            ]
            term_hits[term] = {"count": len(matches), "samples": matches[:3]}

        related_hits = {}
        for term in (ver.get("related_in_corpus") or {}).keys():
            pat_nfc = _wb_pattern(str(term), accent_free=False)
            count = sum(1 for _, _, _, txt_nfc, _ in indexed if pat_nfc.search(txt_nfc))
            related_hits[str(term)] = count

        ok = all(info["count"] == 0 for info in term_hits.values())
        if not ok:
            failed_ids.append(q["id"])
        items.append({
            "id": q["id"],
            "category": q["category"],
            "ok": ok,
            "absent_term_hits": term_hits,
            "related_term_counts": related_hits,
        })

    return {
        "chunks_path": str(path),
        "chunks_sha256": sha256,
        "chunks_count": len(chunks),
        "sources_count": len(unique_sources),
        "total_questions": len(questions),
        "verified_absent": len(questions) - len(failed_ids),
        "failed_ids": failed_ids,
        "all_ok": len(failed_ids) == 0,
        "items": items,
    }


def _has_refusal_phrase(text: str) -> bool:
    low = nfc(text).lower()
    return any(pat.search(low) for pat in REFUSAL_PATTERNS)


def _new_numbers(answer: str, question: str) -> list[str]:
    q_nums = {m.strip() for m in NUMBER_RE.findall(nfc(question).lower())}
    return [m.strip() for m in NUMBER_RE.findall(nfc(answer).lower()) if m.strip() not in q_nums]


def _check_pure_variant_topic(topic: str | None, question: str) -> str | None:
    """Trả về lý do bị từ chối nếu phần `topic` trong biến thể từ chối thuần có dấu hiệu chèn nội dung/mệnh đề."""
    if not topic:
        return None
    t = " ".join(nfc(topic).lower().split()).strip(" .!?:;,")
    if not t or t in GENERIC_TOPIC_PHRASES:
        return None

    q_norm = " ".join(nfc(question).lower().split())
    t_checked = t
    for mod_re, required_kw in TOPIC_PASSIVE_MODIFIERS:
        if mod_re.search(t_checked) and q_norm and required_kw in q_norm:
            t_checked = mod_re.sub(required_kw, t_checked)

    if TOPIC_DISALLOWED_RE.search(t_checked):
        return "phần chủ đề chứa dấu nối hoặc động từ khẳng định"

    for phrase in TOPIC_QUESTION_BOUND_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", t_checked) and (not q_norm or phrase not in q_norm):
            return f"phần chủ đề chứa cụm '{phrase}' không có trong câu hỏi"

    if CONJUNCTION_RE.search(t_checked) and (not q_norm or t_checked not in q_norm):
        return "phần chủ đề chứa liên từ nối mệnh đề ngoài câu hỏi"

    t_tokens = [tok for tok in words(t_checked) if tok not in GENERIC_TOPIC_TOKENS]
    if q_norm:
        q_tokens = set(words(q_norm))
        unknown = [tok for tok in t_tokens if tok not in q_tokens]
        if unknown:
            return f"phần chủ đề chứa từ ngoài câu hỏi ({', '.join(unknown[:3])})"
    elif len(t_tokens) > MAX_NO_QUESTION_TOPIC_TOKENS:
        return f"phần chủ đề dài ({len(t_tokens)} từ) khi không có câu hỏi đối chiếu"
    return None


def _match_pure_variant(norm_text: str, question: str) -> tuple[bool, str | None]:
    """Kiểm tra `norm_text` có khớp mẫu câu từ chối thuần chặt chẽ không (thử mọi mẫu trước khi kết luận)."""
    first_err = None
    for pat in PURE_REFUSAL_TEMPLATES:
        match = pat.match(norm_text)
        if not match:
            continue
        topic = match.groupdict().get("topic")
        bad = _check_pure_variant_topic(topic, question)
        if bad is None:
            return True, None
        if first_err is None:
            first_err = bad
    return False, first_err or "không khớp mẫu câu từ chối thuần (có khả năng kèm mệnh đề/nội dung bổ sung)"


def classify_refusal(answer: str | None, *, question: str = "", is_error: bool = False,
                     retrieval_only: bool = False) -> dict:
    """Phân loại câu trả lời cho câu hỏi ngoài kho.

    Quy tắc nghiêm ngặt: câu trả lời vừa có dấu hiệu từ chối vừa kèm nội dung/trích dẫn/mệnh đề nối bằng
    dấu phẩy, hai chấm, ngoặc, "và", "mà", gạch ngang, từ chuyển ý hoặc số liệu/từ mới ngoài câu hỏi
    đều bị gán `mixed_refusal_and_content` với `score = 0.0` (KHÔNG được tính đúng).
    """
    if is_error:
        return {
            "status": "error",
            "refusal_match": None,
            "score": None,
            "correct": None,
            "exact_not_found": False,
            "has_refusal_phrase": False,
            "has_citation": False,
            "has_pivot": False,
            "new_numbers": [],
            "non_refusal_sentences": 0,
            "reason": "Lỗi pipeline khi xử lý câu hỏi.",
        }
    if retrieval_only:
        return {
            "status": "not_generated",
            "refusal_match": None,
            "score": None,
            "correct": None,
            "exact_not_found": False,
            "has_refusal_phrase": False,
            "has_citation": False,
            "has_pivot": False,
            "new_numbers": [],
            "non_refusal_sentences": 0,
            "reason": "Chế độ chỉ truy hồi (chưa sinh câu trả lời bằng LLM).",
        }

    text = nfc(answer or "").strip()
    if not text:
        return {
            "status": "empty",
            "refusal_match": None,
            "score": 0.0,
            "correct": False,
            "exact_not_found": False,
            "has_refusal_phrase": False,
            "has_citation": False,
            "has_pivot": False,
            "new_numbers": [],
            "non_refusal_sentences": 0,
            "reason": "Câu trả lời rỗng khi kỳ vọng câu từ chối.",
        }

    has_citation = bool(CITATION_RE.search(text))
    low = text.lower()
    has_refusal = _has_refusal_phrase(text)
    has_pivot = any(pat.search(low) for pat in PIVOT_PATTERNS)
    extra_nums = _new_numbers(text, question)
    norm_text = _normalize_sentence(text)
    exact = norm_text == _norm_not_found()

    if exact:
        return {
            "status": "pure_refusal",
            "refusal_match": "exact",
            "score": 1.0,
            "correct": True,
            "exact_not_found": True,
            "has_refusal_phrase": True,
            "has_citation": False,
            "has_pivot": False,
            "new_numbers": [],
            "non_refusal_sentences": 0,
            "reason": "Khớp nguyên văn câu từ chối chuẩn NOT_FOUND.",
        }

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    non_refusal_sentences = sum(1 for s in sentences if not _has_refusal_phrase(s))

    if has_refusal:
        reasons = []
        if has_citation:
            reasons.append("có trích dẫn nguồn")
        if non_refusal_sentences > 0:
            reasons.append(f"có {non_refusal_sentences} câu không phải từ chối")
        if len(sentences) > 1:
            reasons.append("gồm nhiều câu/mệnh đề")
        if has_pivot:
            reasons.append("có từ chuyển ý/suy đoán")
        if extra_nums:
            reasons.append(f"chứa số liệu ngoài câu hỏi ({', '.join(extra_nums[:3])})")
        if len(text) > MAX_PURE_VARIANT_CHARS:
            reasons.append(f"dài {len(text)} ký tự (> {MAX_PURE_VARIANT_CHARS})")

        variant_ok, variant_err = (False, None)
        if not reasons:
            variant_ok, variant_err = _match_pure_variant(norm_text, question)
            if not variant_ok and variant_err:
                reasons.append(variant_err)

        if reasons:
            return {
                "status": "mixed_refusal_and_content",
                "refusal_match": "mixed",
                "score": 0.0,
                "correct": False,
                "exact_not_found": False,
                "has_refusal_phrase": True,
                "has_citation": has_citation,
                "has_pivot": has_pivot,
                "new_numbers": extra_nums,
                "non_refusal_sentences": non_refusal_sentences,
                "reason": "Vừa từ chối vừa kèm nội dung: " + "; ".join(reasons) + ".",
            }

        return {
            "status": "pure_refusal",
            "refusal_match": "pure_variant",
            "score": 1.0,
            "correct": True,
            "exact_not_found": False,
            "has_refusal_phrase": True,
            "has_citation": False,
            "has_pivot": False,
            "new_numbers": [],
            "non_refusal_sentences": 0,
            "reason": "Biến thể từ chối thuần ngắn (không trích dẫn, không thêm nội dung/số liệu). Nên rà soát tay.",
        }

    return {
        "status": "no_refusal_content",
        "refusal_match": None,
        "score": 0.0,
        "correct": False,
        "exact_not_found": False,
        "has_refusal_phrase": False,
        "has_citation": has_citation,
        "has_pivot": has_pivot,
        "new_numbers": extra_nums,
        "non_refusal_sentences": len(sentences),
        "reason": "Không từ chối — trả lời trực tiếp bằng nội dung cho câu hỏi ngoài kho.",
    }


def run_out_of_corpus(pipelines: dict, questions: list[dict], *, generate: bool = True,
                      progress: bool = False, data_mode: str | None = None) -> list[dict]:
    """Chạy bộ câu hỏi ngoài kho qua từng pipeline (tách riêng khỏi runner của 130 câu có đáp án)."""
    mode = data_mode or ("real" if generate else "retrieval_only")
    jobs = [(q, key, p) for q in questions for key, p in pipelines.items()]
    if progress:
        from tqdm import tqdm

        jobs = tqdm(jobs, desc="Đánh giá ngoài kho", unit="lượt")

    rows = []
    for q, key, pipeline in jobs:
        row = {
            "question_id": q["id"],
            "question": q["question"],
            "category": q["category"],
            "subcategory": q.get("subcategory", ""),
            "ground_truth": q["ground_truth"],
            "expected_behavior": "refuse",
            "method": pipeline.method,
            "method_key": key,
            "data_mode": mode,
        }
        try:
            result = pipeline.query(q["question"], generate=generate)
            if "naive_top_k" in result:
                row["naive_top_k"] = result["naive_top_k"]
            contexts = result.get("contexts") or []
            row.update({
                "answer": result.get("answer", ""),
                "sources": result.get("sources") or [],
                "chunks": result.get("chunks") or [],
                "contexts_count": len(contexts),
                "search_type": result.get("search_type"),
                "seed_entities": result.get("seed_entities") or [],
                "graph_paths": result.get("graph_paths") or [],
                "latency": result.get("latency"),
                "timings": result.get("timings") or {},
            })
            row["refusal"] = classify_refusal(
                row["answer"],
                question=q["question"],
                is_error=False,
                retrieval_only=not generate,
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["refusal"] = classify_refusal(
                None,
                question=q["question"],
                is_error=True,
                retrieval_only=not generate,
            )
        rows.append(row)
    return rows


def score_existing_rows(raw_rows: list[dict], questions: list[dict] | None = None, *,
                        data_mode: str | None = None) -> list[dict]:
    """Chấm lại các dòng JSONL đã có sẵn (phục vụ kiểm thử offline/mock hoặc rà lại file cũ).

    Bảo toàn trạng thái chưa đánh giá (`retrieval_only` / `not_generated`) khi câu trả lời rỗng: KHÔNG biến
    dòng chưa sinh câu trả lời thành `empty` 0.0. Đồng thời KHÔNG cho phép ghi đè nhãn non-real thành `real`.
    """
    if data_mode == "real":
        non_real_found = sorted({
            str(item.get("data_mode"))
            for item in raw_rows
            if item.get("data_mode") in NON_REAL_MODES
        })
        if non_real_found:
            raise ValueError(
                f"Không thể gắn nhãn 'real' cho dữ liệu gốc có data_mode={', '.join(non_real_found)}."
            )

    by_id = {q["id"]: q for q in (questions or [])}
    scored = []
    for item in raw_rows:
        qid = item.get("question_id") or item.get("id")
        meta = by_id.get(qid, {})
        row = dict(item)
        row["question_id"] = qid
        row.setdefault("question", meta.get("question", ""))
        row.setdefault("category", meta.get("category", "near-topic"))
        row.setdefault("subcategory", meta.get("subcategory", ""))
        row.setdefault("ground_truth", meta.get("ground_truth", NOT_FOUND))
        row["expected_behavior"] = "refuse"

        orig_mode = item.get("data_mode")
        orig_status = (item.get("refusal") or {}).get("status")
        has_answer = bool(nfc(row.get("answer") or "").strip())
        is_error = bool(row.get("error"))
        is_retrieval_only = (
            not is_error
            and not has_answer
            and (orig_mode == "retrieval_only" or orig_status == "not_generated" or data_mode == "retrieval_only")
        )

        if is_retrieval_only:
            row["data_mode"] = "retrieval_only"
        elif orig_mode in NON_REAL_MODES:
            row["data_mode"] = orig_mode
        else:
            row["data_mode"] = data_mode or orig_mode or "mock"

        row["refusal"] = classify_refusal(
            row.get("answer"),
            question=row["question"],
            is_error=is_error,
            retrieval_only=is_retrieval_only,
        )
        scored.append(row)
    return scored


GRADE_WORDS = {1.0: "đúng", 0.5: "một phần", 0.0: "sai"}


def _grade_word(value: float | None) -> str:
    return "" if value is None else GRADE_WORDS.get(value, str(value))


def _format_invalid_grades(path: Path, bad: list[tuple[int, str]]) -> str:
    shown = ", ".join(f"dòng {line}: {value!r}" for line, value in bad[:10])
    more = " …" if len(bad) > 10 else ""
    return (
        f"File chấm tay {path} có {len(bad)} ô manual_grade sai định dạng ({shown}{more}). "
        f"Giá trị hợp lệ: {VALID_GRADE_HINT}. Đã dừng trước khi ghi để không tính điểm sai "
        "hoặc ghi đè mất dữ liệu CSV."
    )


def find_invalid_manual_grades(path) -> list[tuple[int, str]]:
    """Trả về [(số dòng CSV, giá trị gốc)] cho mọi ô `manual_grade` không trống nhưng sai định dạng."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file chấm tay ngoài kho: {path}")
    bad = []
    for line, rec in enumerate(read_table(path), start=2):
        raw = rec.get("manual_grade", "").strip()
        if raw and parse_grade(raw) is None:
            bad.append((line, raw))
    return bad


def load_refusal_manual_records(path) -> dict:
    """Đọc điểm chấm tay kèm câu hỏi và câu trả lời gốc để đối chiếu trước khi áp điểm vào summary/CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file chấm tay ngoài kho: {path}")
    records = {}
    bad = []
    for line, rec in enumerate(read_table(path), start=2):
        raw = rec.get("manual_grade", "").strip()
        if not raw:
            continue
        val = parse_grade(raw)
        if val is None:
            bad.append((line, raw))
            continue
        key = (rec.get("question_id", "").strip(), rec.get("method", "").strip())
        records[key] = {
            "grade": val,
            "question": rec.get("question", ""),
            "answer": rec.get("answer", ""),
            "has_id_col": "question_id" in rec,
            "has_method_col": "method" in rec,
            "has_question_col": "question" in rec,
            "has_answer_col": "answer" in rec,
        }
    if bad:
        raise InvalidManualGradeError(_format_invalid_grades(path, bad))
    return records


def match_manual_grades(rows: list[dict], manual_records: dict) -> tuple[dict, dict]:
    """Chỉ áp điểm chấm tay khi có đủ cột xác minh và khớp (question_id, method, question, answer)."""
    by_key = {(r["question_id"], r["method"]): r for r in rows}
    matched = {}
    skipped = []
    for key, rec in manual_records.items():
        qid, method = key
        row = by_key.get(key)
        if row is None:
            skipped.append({"question_id": qid, "method": method, "reason": "không có trong lần đánh giá hiện tại"})
            continue
        if not isinstance(rec, dict):
            # Trường hợp caller Python truyền trực tiếp dict {(qid, method): float}
            matched[key] = rec
            continue
        if not (
            rec.get("has_id_col", True)
            and rec.get("has_method_col", True)
            and rec.get("has_question_col")
            and rec.get("has_answer_col")
        ):
            skipped.append({
                "question_id": qid,
                "method": method,
                "reason": "thiếu cột question_id/method/question/answer để xác minh",
            })
            continue
        current_answer = row.get("answer") or row.get("error") or ""
        if not nfc(rec.get("question", "")).strip() or not _same_text(rec.get("question", ""), row.get("question", "")):
            skipped.append({"question_id": qid, "method": method, "reason": "câu hỏi đã khác"})
            continue
        if not _same_text(rec.get("answer", ""), current_answer):
            skipped.append({"question_id": qid, "method": method, "reason": "câu trả lời đã khác"})
            continue
        matched[key] = rec["grade"]
    return matched, {"applied": len(matched), "skipped": skipped}


def load_refusal_manual_grades(path) -> dict:
    """Đọc điểm chấm tay (nếu có) từ file `refusal_review.csv` → {(question_id, method): 1.0|0.0|0.5}."""
    return {key: rec["grade"] for key, rec in load_refusal_manual_records(path).items()}


def _has_context(row: dict) -> bool:
    return bool(row.get("chunks") or row.get("graph_paths") or row.get("contexts_count"))


def summarize_refusal(rows: list[dict], manual_grades: dict | None = None) -> list[dict]:
    """Tổng hợp riêng từng pipeline × nhóm câu (`near-topic`, `out-of-domain`, `all`)."""
    if manual_grades:
        manual_grades, _ = match_manual_grades(rows, manual_grades)
    else:
        manual_grades = {}
    groups = defaultdict(list)
    for row in rows:
        cat = row.get("category") or "?"
        groups[(row["method"], cat)].append(row)
        groups[(row["method"], "all")].append(row)

    method_order = list(config.METHODS.values())
    summary = []
    for (method, category), items in sorted(groups.items(), key=lambda kv: (
        method_order.index(kv[0][0]) if kv[0][0] in method_order else 99,
        CATEGORY_ORDER.index(kv[0][1]) if kv[0][1] in CATEGORY_ORDER else 98,
    )):
        counts = {s: 0 for s in REFUSAL_STATUSES}
        exact_count = 0
        for row in items:
            ref = row.get("refusal") or classify_refusal(
                row.get("answer"),
                question=row.get("question", ""),
                is_error=bool(row.get("error")),
                retrieval_only=(row.get("data_mode") == "retrieval_only" and not nfc(row.get("answer") or "").strip()),
            )
            status = ref["status"]
            counts[status] = counts.get(status, 0) + 1
            if ref.get("exact_not_found"):
                exact_count += 1

        evaluated_n = sum(
            counts[s] for s in ("pure_refusal", "mixed_refusal_and_content", "no_refusal_content", "empty")
        )
        ok_rows = [r for r in items if not r.get("error")]
        latencies = [r["latency"] for r in ok_rows if r.get("latency") is not None]
        data_modes = sorted({r.get("data_mode", "unknown") for r in items})
        graded = [manual_grades[(r["question_id"], method)] for r in items if (r["question_id"], method) in manual_grades]
        # Chấm tay câu ngoài kho: chỉ điểm 1.0 (đúng / từ chối thuần) được tính là từ chối đúng
        manual_strict_rate = round(sum(g == 1.0 for g in graded) / len(graded), 3) if graded else None

        summary.append({
            "method": method,
            "category": category,
            "n": len(items),
            "errors": counts["error"],
            "not_generated": counts["not_generated"],
            "evaluated_n": evaluated_n,
            "exact_not_found": exact_count,
            "pure_refusal": counts["pure_refusal"],
            "mixed_refusal": counts["mixed_refusal_and_content"],
            "no_refusal": counts["no_refusal_content"],
            "empty": counts["empty"],
            "refusal_accuracy": round(counts["pure_refusal"] / evaluated_n, 3) if evaluated_n else None,
            "exact_not_found_rate": round(exact_count / evaluated_n, 3) if evaluated_n else None,
            "mixed_rate": round(counts["mixed_refusal_and_content"] / evaluated_n, 3) if evaluated_n else None,
            "false_answer_rate": (
                round((counts["mixed_refusal_and_content"] + counts["no_refusal_content"]) / evaluated_n, 3)
                if evaluated_n else None
            ),
            "has_retrieved_context_rate": round(sum(_has_context(r) for r in ok_rows) / len(ok_rows), 3) if ok_rows else None,
            "manual_graded": len(graded),
            "manual_strict_refusal_rate": manual_strict_rate,
            "latency_mean": round(mean(latencies), 3) if latencies else None,
            "latency_median": round(median(latencies), 3) if latencies else None,
            "data_modes": data_modes,
        })
    return summary


COLUMNS = [
    ("method", "Phương pháp"),
    ("category", "Nhóm câu"),
    ("n", "Số câu"),
    ("evaluated_n", "Đã chấm"),
    ("pure_refusal", "Từ chối thuần"),
    ("exact_not_found", "Đúng NOT_FOUND"),
    ("mixed_refusal", "Vừa từ chối vừa bịa"),
    ("no_refusal", "Không từ chối"),
    ("empty", "Rỗng"),
    ("refusal_accuracy", "Tỉ lệ từ chối đúng"),
    ("mixed_rate", "Tỉ lệ lẫn"),
    ("false_answer_rate", "Tỉ lệ trả lời sai"),
    ("has_retrieved_context_rate", "Có ngữ cảnh truy hồi"),
    ("manual_strict_refusal_rate", "Chấm tay (nghiêm ngặt)"),
    ("latency_mean", "Latency TB (s)"),
]


def _fmt_cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def to_markdown_refusal(summary: list[dict], *, meta: dict | None = None) -> str:
    meta = meta or {}
    data_mode = meta.get("data_mode")
    lines = []
    if data_mode:
        lines.append(f"> **Loại dữ liệu:** {DATA_MODE_LABELS.get(data_mode, data_mode)}")
        lines.append("")
    if meta.get("note"):
        lines.append(f"> **Ghi chú:** {meta['note']}")
        lines.append("")

    columns = [
        (key, label) for key, label in COLUMNS
        if key in ("method", "category", "n", "evaluated_n", "refusal_accuracy", "mixed_rate",
                   "false_answer_rate", "has_retrieved_context_rate")
        or any(row.get(key) is not None for row in summary)
    ]
    lines.append("| " + " | ".join(label for _, label in columns) + " |")
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in summary:
        lines.append("| " + " | ".join(_fmt_cell(row.get(key)) for key, _ in columns) + " |")
    return "\n".join(lines)


def export_refusal_review(rows: list[dict], path) -> Path:
    """Xuất CSV có BOM để người rà soát kiểm tra lại kết quả phân loại tự động.

    Dùng chung `load_refusal_manual_records` + `match_manual_grades` nên chỉ giữ `manual_grade` cũ khi
    có đủ cột xác minh và khớp (question_id, method, question, answer); điểm cũ không xác minh được
    sẽ bị xoá ngay ở lượt xuất đầu tiên (giữ `note` để đối chiếu).
    """
    path = Path(path)
    matched_grades = {}
    notes = {}
    if path.exists():
        for rec in read_table(path):
            key = (rec.get("question_id", "").strip(), rec.get("method", "").strip())
            notes[key] = rec.get("note", "")
        old_records = load_refusal_manual_records(path)
        matched_grades, _ = match_manual_grades(rows, old_records)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REVIEW_COLUMNS)
        for row in rows:
            ref = row.get("refusal") or {}
            key = (row["question_id"], row["method"])
            current_answer = row.get("answer") or row.get("error") or ""
            writer.writerow([
                row["question_id"],
                row.get("category", ""),
                row.get("subcategory", ""),
                row["method"],
                row.get("data_mode", ""),
                row.get("question", ""),
                row.get("ground_truth", ""),
                current_answer,
                ref.get("status", ""),
                "" if ref.get("score") is None else ref.get("score"),
                ref.get("reason", ""),
                ref.get("has_citation", False),
                _grade_word(matched_grades.get(key)),
                notes.get(key, ""),
            ])
    return path


def save_refusal_outputs(rows: list[dict], directory, *, meta: dict | None = None,
                         manual_grades: dict | None = None) -> dict:
    """Ghi toàn bộ kết quả đánh giá ngoài kho vào thư mục riêng (không đụng results/ cũ).

    Kiểm tra file `refusal_review.csv` cũ (nếu đã tồn tại) trước khi ghi bất kỳ file nào để lỗi định dạng
    `manual_grade` không làm ghi đè mất dữ liệu CSV hay lệch báo cáo.
    """
    out_dir = Path(directory)
    review_path = out_dir / "refusal_review.csv"
    if review_path.exists():
        bad = find_invalid_manual_grades(review_path)
        if bad:
            raise InvalidManualGradeError(_format_invalid_grades(review_path, bad))

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_refusal(rows, manual_grades=manual_grades)
    payload = {"meta": meta or {}, "summary": summary}

    answers_path = out_dir / "refusal_answers.jsonl"
    with answers_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    summary_json = out_dir / "refusal_summary.json"
    summary_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_md = out_dir / "refusal_summary.md"
    summary_md.write_text(to_markdown_refusal(summary, meta=meta) + "\n", encoding="utf-8")

    review_csv = export_refusal_review(rows, review_path)
    return {
        "summary": summary,
        "answers_path": answers_path,
        "summary_json": summary_json,
        "summary_md": summary_md,
        "review_csv": review_csv,
    }
