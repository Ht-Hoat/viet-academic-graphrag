"""Dựng đồ thị tri thức KHÔNG dùng LLM — bản đối chứng cho bản trích xuất bằng LLM (extract.py).

Thực thể: luật + từ điển do nhóm tự soạn
  - tên kỹ thuật viết tắt / CamelCase / có chữ số: CNN, PhoBERT, F1-score, TF-IDF, VLSP 2016
  - cụm tiếng Anh viết hoa từng từ: Support Vector Machine, VinAI Research
  - tên người Việt: họ phổ biến + 1–3 âm tiết viết hoa (Nguyễn Lê Minh, Nguyen Trong Tu)
  - tổ chức: "Trường Đại học / Học viện / Viện / Trung tâm …" + các từ viết hoa
  - bài toán, khái niệm: từ điển cụm từ tiếng Việt (tách từ, phân loại văn bản, học sâu…)
  Loại thực thể: từ điển tên (độ đo, công cụ, tổ chức, bộ dữ liệu) → từ đứng ngay trước ("bộ dữ liệu X",
  "độ đo X") → mặc định METHOD.
Quan hệ: mẫu câu giữa hai thực thể trong cùng một câu ("X dựa trên Y" → sử_dụng, "X do Y phát triển" → Y đề_xuất X);
  liệt kê "Y, Z và W" sau mẫu thì dùng chung quan hệ; hai thực thể đứng gần nhau mà không khớp mẫu nào →
  liên_quan_đến (đồng xuất hiện).

Đầu ra cùng định dạng với output LLM nên đi qua đúng bước làm sạch / gộp của extract.py: hai đồ thị chỉ khác nhau ở
khâu trích xuất, so sánh được với nhau.
"""
import re
from collections import Counter

from src.data.chunker import to_chunk
from src.graph.extract import aggregate, write_graph
from src.text import nfc

# ===== Từ điển =====
SURNAMES = {"Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi", "Đỗ", "Ngô",
            "Dương", "Đinh", "Trịnh", "Trương", "Đoàn", "Lưu", "Quách", "Kiều", "Triệu", "Lại", "Hứa", "Mạc"}
# Họ trùng với từ thường hoặc địa danh ("Hà Nội", "Mai", "Cao Bằng") → đòi ít nhất 2 âm tiết viết hoa phía sau
AMBIGUOUS_SURNAMES = {"Hà", "Mai", "Cao", "Lâm", "Hồ", "La", "Lý", "Tô", "Thái", "Chu", "Từ", "Đào", "Lương", "Tạ",
                      "Châu", "Văn", "Thân"}
ASCII_SURNAMES = {"Nguyen", "Tran", "Le", "Pham", "Hoang", "Huynh", "Phan", "Vu", "Vo", "Dang", "Bui", "Do", "Ngo",
                  "Duong", "Dinh", "Trinh", "Truong", "Doan", "Luong", "Dao"}
NOT_PERSONS = {"hà nội", "hồ chí minh", "hà tĩnh", "hà nam", "hà giang", "cao bằng", "lâm đồng", "thái nguyên",
               "thái bình", "lý thuyết", "mai sau"}

METRICS = {"f1", "f1-score", "f-score", "f-measure", "precision", "recall", "accuracy", "bleu", "rouge", "rouge-1",
           "rouge-2", "rouge-l", "mrr", "map", "ndcg", "auc", "mae", "mse", "rmse", "smatch", "perplexity",
           "macro-f1", "micro-f1", "cosine", "jaccard", "kappa"}
TOOLS = {"vncorenlp", "underthesea", "pyvi", "faiss", "scikit-learn", "sklearn", "tensorflow", "pytorch", "keras",
         "nltk", "spacy", "gensim", "streamlit", "langchain", "llamaindex", "huggingface", "elasticsearch", "neo4j",
         "python", "java", "rdrsegmenter", "vntokenizer", "jvntextpro", "weka", "matlab", "chromadb", "chroma",
         "docker", "flask", "fastapi", "rasa", "openai api", "google colab", "colab", "excel"}
ORGS = {"google", "facebook", "microsoft", "openai", "vinai", "vinai research", "fpt", "viettel", "meta", "ibm",
        "amazon", "nvidia", "stanford", "anthropic", "deepmind", "facebook ai", "google research", "google ai",
        "vnu", "đhqg", "uit", "hust", "ieee", "acl", "vlsp"}
ORG_WORDS = {"research", "university", "institute", "lab", "laboratory", "inc", "association", "foundation",
             "center", "centre", "department", "school", "college", "academy", "corporation", "company"}
DATASET_HINTS = ("corpus", "dataset", "treebank", "benchmark", "vlsp ", "uit-", "vnnews", "viquad", "vnds", "sst-",
                 "billsum", "squad", "xnli", "glue", "imdb", "wikipedia", "wiki")
CONCEPT_ACRONYMS = {"nlp", "ai", "ml", "ir", "qa", "llm", "rag", "api", "gpu", "cpu", "pos", "ner"}
# Viết tắt hay gặp nhưng không phải thực thể (thư mục, đơn vị, ký hiệu trong công thức / bảng)
STOP_TOKENS = {"isbn", "issn", "doi", "url", "http", "https", "www", "pdf", "usa", "tp", "fp", "fn", "tn", "pp",
               "vol", "no", "fig", "tab", "etc", "et", "al", "ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi",
               "cntt", "gs", "pgs", "ts", "ths", "ks", "cn", "đh", "tt", "ct", "vp", "np", "ok", "id", "vs", "kb",
               "mb", "gb", "ms", "dl", "cs", "cls", "sep", "pad", "unk"}

TASKS = ["phân loại văn bản", "phân lớp văn bản", "phân loại chủ đề", "phân loại ý định", "phân loại câu hỏi",
         "phân loại cảm xúc", "phân loại", "tóm tắt văn bản", "tóm tắt tự động", "tóm tắt trích rút",
         "tóm tắt tóm lược", "nhận dạng thực thể có tên", "nhận dạng thực thể", "nhận diện thực thể",
         "trích xuất thông tin", "trích rút thông tin", "trích xuất quan hệ", "trích rút quan hệ",
         "trích xuất từ khóa", "trích xuất từ khoá", "trích rút từ khóa", "tách từ", "gán nhãn từ loại",
         "phân tích cú pháp", "phân tích cú pháp phụ thuộc", "phân tích cảm xúc", "phân tích quan điểm",
         "nhận dạng cảm xúc", "phát hiện tin giả", "hỏi đáp", "hỏi – đáp", "hỏi-đáp", "trả lời câu hỏi",
         "dịch máy", "sinh văn bản", "tìm kiếm thông tin", "truy hồi thông tin", "gom cụm văn bản",
         "phân cụm văn bản", "gom cụm", "phân cụm", "độ tương đồng văn bản", "tương đồng văn bản",
         "tương đồng ngữ nghĩa", "gán nhãn vai nghĩa", "nhận dạng giọng nói", "phát hiện khía cạnh",
         "sentiment analysis", "text classification", "named entity recognition", "question answering",
         "machine translation", "text summarization"]
CONCEPTS = ["học máy", "học sâu", "học có giám sát", "học không giám sát", "học bán giám sát", "học tăng cường",
            "học chuyển giao", "mạng nơ-ron", "mạng nơ ron", "mạng neural", "mạng thần kinh",
            "xử lý ngôn ngữ tự nhiên", "mô hình ngôn ngữ lớn", "mô hình ngôn ngữ", "word embedding", "nhúng từ",
            "véc-tơ từ", "vector từ", "đồ thị tri thức", "cơ chế chú ý", "self-attention", "tiền huấn luyện",
            "tinh chỉnh", "fine-tuning", "n-gram", "bag of words", "túi từ", "trí tuệ nhân tạo", "dữ liệu lớn",
            "chatbot", "đặc trưng"]
PHRASE_TYPES = {**{p: "TASK" for p in TASKS}, **{p: "CONCEPT" for p in CONCEPTS}}
# Cụm từ đứng ngay trước tên → loại của tên ("bộ dữ liệu UIT-VSFC" → DATASET)
TYPE_TRIGGERS = [
    (("bộ dữ liệu", "tập dữ liệu", "kho dữ liệu", "kho ngữ liệu", "ngữ liệu", "dữ liệu", "corpus", "dataset"),
     "DATASET"),
    (("độ đo", "chỉ số", "thước đo", "điểm"), "METRIC"),
    (("công cụ", "thư viện", "phần mềm", "framework", "nền tảng", "hệ thống"), "TOOL"),
    (("mô hình", "thuật toán", "phương pháp", "kiến trúc", "kỹ thuật", "mạng"), "METHOD"),
    (("trường", "viện", "công ty", "tập đoàn", "nhóm nghiên cứu", "phòng thí nghiệm", "tổ chức"), "ORG"),
]
ORG_HEADS = [("trường", "đại", "học"), ("đại", "học"), ("học", "viện"), ("viện",), ("trung", "tâm"), ("công", "ty"),
             ("tập", "đoàn"), ("phòng", "thí", "nghiệm")]
TITLE_CONNECTORS = {"of", "for", "and", "the", "in", "on", "with", "to"}
# Cụm viết hoa chứa các từ này là thông tin thư mục (tên tạp chí, hội nghị, nhà xuất bản) → không lấy
BIBLIO_WORDS = {"journal", "conference", "proceedings", "transactions", "workshop", "symposium", "press", "society",
                "publishing", "publisher", "springer", "elsevier", "volume", "letters", "review", "magazine"}

# ===== Mẫu quan hệ: văn bản NẰM GIỮA thực thể A (trước) và B (sau), đã viết thường =====
_TYPE_WORD = r"(?:\s+(?:mô hình|phương pháp|thuật toán|kỹ thuật|kiến trúc|công cụ|thư viện|bộ dữ liệu|tập dữ liệu" \
             r"|độ đo|đặc trưng|mạng))?"
RELATION_PATTERNS = [
    # (mẫu, quan hệ, đảo chiều, loại A bắt buộc, loại B bắt buộc)
    (r"(?:là\s+)?(?:một\s+)?(?:phiên bản|biến thể|dạng|mạng)?\s*(?:cải tiến|mở rộng|nâng cấp)(?:\s+(?:của|từ|so với|quan trọng với))?",
     "cải_tiến", False, None, None),
    (r"(?:được|đã được)?\s*(?:đề xuất|phát triển|giới thiệu|xây dựng|công bố)\s+bởi", "đề_xuất", True, None, None),
    (r"(?:đã\s+)?(?:đề xuất|giới thiệu|phát triển|công bố|xây dựng)" + _TYPE_WORD, "đề_xuất", False,
     {"PERSON", "ORG", "PAPER"}, None),
    (r"(?:được\s+)?(?:tiền\s+)?(?:huấn luyện|đào tạo|train)(?:\s+lại)?\s+(?:trên|bằng|với|từ)"
     r"(?:\s+(?:bộ|tập|kho)\s+(?:dữ liệu|ngữ liệu))?", "huấn_luyện_trên", False, None, None),
    (r"(?:được\s+)?(?:đánh giá|kiểm thử|thử nghiệm|đo)(?:\s+(?:hiệu quả|hiệu suất|kết quả))?\s+(?:trên|bằng|theo|qua|với)"
     r"(?:\s+(?:bộ|tập)\s+dữ liệu|\s+độ đo)?", "đánh_giá_trên", False, None, None),
    (r"(?:so với|so sánh với|vượt trội(?:\s+hơn)?(?:\s+so với)?|tốt hơn(?:\s+so với)?|cao hơn(?:\s+so với)?"
     r"|kém hơn(?:\s+so với)?|thấp hơn(?:\s+so với)?)", "so_sánh_với", False, None, None),
    (r"(?:là\s+)?(?:thành phần|một phần|bộ phận|lớp)\s+(?:của|trong)", "thành_phần_của", False, None, None),
    (r"(?:thuộc|thuộc về|là thành viên của|làm việc tại|công tác tại|,)", "thuộc_về", False, {"PERSON"}, {"ORG"}),
    (r"(?:được\s+)?(?:sử dụng|dùng|dựa trên|dựa vào|kế thừa|kết hợp(?:\s+với)?|tích hợp|áp dụng)" + _TYPE_WORD,
     "sử_dụng", False, None, None),
    (r"(?:cho|trong|để|nhằm|dùng cho|dùng để|áp dụng cho|áp dụng vào|được áp dụng cho|được áp dụng vào"
     r"|được dùng cho|được dùng để|được sử dụng cho|được sử dụng để|giải quyết|vào)(?:\s+bài toán)?",
     "giải_quyết", False, None, {"TASK"}),
    (r"(?:là|là một|là một loại|là một dạng|là một kiểu|thuộc loại|thuộc nhóm)" + _TYPE_WORD, "là_một", False,
     None, None),
]
# Cho phép tối đa 2 từ đệm trước và sau cụm từ khoá ("X đã được sử dụng rộng rãi trong Y"), trừ từ phủ định và
# liên từ mở mệnh đề mới ("RoBERTa và được dùng cho NER": chủ ngữ là thực thể đầu câu, không phải RoBERTa)
_FILLER_BEFORE = r"(?:(?!(?:không|chưa|chẳng|và|hoặc|nhưng|còn|rồi)\b)[\w-]+\s+){0,2}"
_FILLER_AFTER = r"(?:\s+[\w-]+){0,2}"
RELATION_PATTERNS = [(re.compile(rf"^{_FILLER_BEFORE}(?:{p}){_FILLER_AFTER}$"), rel, rev, ta, tb)
                     for p, rel, rev, ta, tb in RELATION_PATTERNS]
PROPOSE_AFTER = re.compile(r"^\s*(?:đề xuất|phát triển|giới thiệu|xây dựng|công bố)")
LIST_SEPARATOR = re.compile(r"^\s*(?:,|và|hoặc|,\s*và|,\s*hoặc|/)\s*$")
MAX_BETWEEN_CHARS = 60
SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")
TOKEN = re.compile(r"[\w+]+(?:[-.'][\w+]+)*")
WORD = re.compile(r"\w+")


def _ascii_like(token: str) -> bool:
    return all(c.isascii() or c in "Đđ" for c in token)


def heading_words(texts) -> set[str]:
    """Từ in hoa thực ra là chữ thường viết hoa trong tiêu đề ("TIN", "QUAN"): dạng viết thường của nó xuất hiện
    ≥ 3 lần và nhiều gấp đôi dạng in hoa. "BERT" không bị lọc dù "bert" thỉnh thoảng xuất hiện (trong URL, tên file)."""
    lower, upper = Counter(), Counter()
    for text in texts:
        for w in WORD.findall(nfc(text)):
            if w.islower():
                lower[w] += 1
            elif w.isupper():
                upper[w.lower()] += 1
    return {w for w, n in lower.items() if n >= 3 and n >= 2 * upper[w]}


def is_technical(token: str, headings: set[str] = frozenset()) -> bool:
    """Tên kỹ thuật: viết tắt in hoa (CNN), CamelCase (PhoBERT), chữ + số (Word2vec, SST-2) hoặc có trong từ điển."""
    low = token.lower()
    if low in METRICS or low in TOOLS or low in ORGS:
        return True
    if low in STOP_TOKENS or not _ascii_like(token):
        return False
    letters = [c for c in token if c.isalpha()]
    if len(letters) < 2 and not any(c.isdigit() for c in token):
        return False
    if re.fullmatch(r"[A-Za-z]\d+", token) or token[0].isdigit():
        return False  # S1, P2: ký hiệu trong công thức; 20GB, 2e-5: số đo, tham số
    if re.fullmatch(r"(?:[A-Z]\.)+[A-Z]?", token):
        return False  # H.T, N.N: chữ viết tắt tên người trong danh mục tham khảo
    upper = sum(c.isupper() for c in letters)
    if len(letters) >= 2 and upper == len(letters):
        return not (token.isalpha() and low in headings)
    if upper >= 2 and token[0].isupper():
        return True
    return any(c.isdigit() for c in token) and len(letters) >= 2


def _entity_type(name: str, before: str) -> str:
    low = name.lower()
    if low in METRICS:
        return "METRIC"
    if low in TOOLS:
        return "TOOL"
    if low in ORGS or ORG_WORDS & set(low.split()):
        return "ORG"
    if low in CONCEPT_ACRONYMS:
        return "CONCEPT"
    before = before.lower().rstrip()
    for triggers, etype in TYPE_TRIGGERS:
        if any(before.endswith(t) for t in triggers):
            return etype
    if any(h in low + " " for h in DATASET_HINTS):
        return "DATASET"
    return "METHOD"


# ===== Nhận dạng thực thể trong một câu =====
def _tokens(sentence: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(sentence)]


def _only_space(sentence: str, a: int, b: int) -> bool:
    return sentence[a:b].strip() == ""


def _persons(sentence, tokens) -> list[tuple]:
    found = []
    for i, (word, start, end) in enumerate(tokens):
        if word not in SURNAMES and word not in AMBIGUOUS_SURNAMES:
            continue
        j = i
        while (j + 1 < len(tokens) and j - i < 3 and _only_space(sentence, tokens[j][2], tokens[j + 1][1])
               and tokens[j + 1][0][:1].isupper() and not tokens[j + 1][0].isupper()
               and tokens[j + 1][0].isalpha()):
            j += 1
        need = 2 if word in AMBIGUOUS_SURNAMES else 1
        name = sentence[start:tokens[j][2]]
        if j - i >= need and name.lower() not in NOT_PERSONS:
            found.append((start, tokens[j][2], name, "PERSON"))
    return found


def _orgs(sentence, tokens) -> list[tuple]:
    lowered = [t[0].lower() for t in tokens]
    found = []
    for i in range(len(tokens)):
        for head in ORG_HEADS:
            if tuple(lowered[i:i + len(head)]) != head or not tokens[i][0][:1].isupper():
                continue
            j = i + len(head) - 1
            last = None
            while j + 1 < len(tokens) and _only_space(sentence, tokens[j][2], tokens[j + 1][1]):
                nxt = tokens[j + 1][0]
                if nxt[:1].isupper():
                    j, last = j + 1, j + 1
                elif (j + 2 < len(tokens) and tokens[j + 2][0][:1].isupper()
                      and _only_space(sentence, tokens[j + 1][2], tokens[j + 2][1])):
                    j += 1  # một từ viết thường nối giữa: "Đại học Bách khoa Hà Nội"
                else:
                    break
            if last is not None:
                found.append((tokens[i][1], tokens[last][2], sentence[tokens[i][1]:tokens[last][2]], "ORG"))
            break
    return found


def _technical_spans(sentence, tokens, headings) -> list[tuple]:
    """Tên kỹ thuật đơn lẻ, và cụm tiếng Anh viết hoa từng từ (≥ 2 từ, ít nhất 1 từ thường viết hoa chữ đầu)."""
    found, i = [], 0
    is_title = [bool(re.fullmatch(r"[A-Z][a-z]+", t[0])) for t in tokens]
    is_tech = [is_technical(t[0], headings) for t in tokens]
    while i < len(tokens):
        j, words_in_run, has_title = i, 0, False
        while j < len(tokens):
            word = tokens[j][0]
            if j > i and not _only_space(sentence, tokens[j - 1][2], tokens[j][1]):
                break
            if is_title[j] or is_tech[j]:
                words_in_run, has_title = words_in_run + 1, has_title or is_title[j]
                j += 1
            elif (word in TITLE_CONNECTORS and words_in_run and j + 1 < len(tokens)
                  and (is_title[j + 1] or is_tech[j + 1])):
                j += 1
            else:
                break
        run_end = j
        if tokens[i][0] in ASCII_SURNAMES and words_in_run > 4:
            run_end, words_in_run = i + 4, 4  # tên người không dấu tối đa 4 âm tiết; phần sau là cụm riêng
        if words_in_run >= 2 and has_title and _ascii_like(sentence[tokens[i][1]:tokens[run_end - 1][2]]):
            name = sentence[tokens[i][1]:tokens[run_end - 1][2]]
            if not BIBLIO_WORDS & {w.lower() for w in name.split()}:
                first = tokens[i][0]
                etype = "PERSON" if first in ASCII_SURNAMES and words_in_run <= 4 else None
                found.append((tokens[i][1], tokens[run_end - 1][2], name, etype))
            i = run_end
            continue
        if is_tech[i]:
            start, end = tokens[i][1], tokens[i][2]
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if nxt and re.fullmatch(r"(?:19|20)\d\d", nxt[0]) and sentence[end:nxt[1]] == " ":
                end = nxt[2]  # "VLSP 2016"
            found.append((start, end, sentence[start:end], None))
        i += 1
    return found


def _phrases(sentence) -> list[tuple]:
    lowered = sentence.lower()
    found = []
    for phrase, etype in PHRASE_TYPES.items():
        for m in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", lowered):
            found.append((m.start(), m.end(), sentence[m.start():m.end()], etype))
    return found


def _merge_abbreviations(sentence: str, mentions: list[dict]) -> list[dict]:
    """"Long Short Term Memory (LSTM)" / "LSTM (Long Short Term Memory)": tên trong ngoặc ngay sau một thực thể là
    cách viết khác của nó, không phải thực thể riêng. Giữ tên xuất hiện trước; "after" = vị trí sau dấu ")"."""
    merged = []
    for m in mentions:
        prev = merged[-1] if merged else None
        if (prev and sentence[prev["after"]:m["start"]].strip() == "("
                and sentence[m["end"]:].lstrip().startswith(")")):
            prev["after"] = sentence.index(")", m["end"]) + 1
            continue
        merged.append(dict(m, after=m["end"]))
    return merged


def find_entities(sentence: str, headings: set[str] = frozenset()) -> list[dict]:
    """Thực thể trong câu, không chồng lấn (ưu tiên đoạn dài hơn), theo thứ tự xuất hiện."""
    tokens = _tokens(sentence)
    candidates = _persons(sentence, tokens) + _orgs(sentence, tokens) + _technical_spans(sentence, tokens, headings)
    candidates += _phrases(sentence)
    chosen = []
    for start, end, name, etype in sorted(candidates, key=lambda c: (-(c[1] - c[0]), c[0])):
        if all(end <= s or start >= e for s, e, *_ in chosen):
            chosen.append((start, end, name, etype or _entity_type(name, sentence[max(0, start - 25):start])))
    mentions = [{"start": s, "end": e, "name": n, "type": t} for s, e, n, t in sorted(chosen)]
    return _merge_abbreviations(sentence, mentions)


# ===== Quan hệ =====
def _normalize_between(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _pattern_relation(between: str, a: dict, b: dict) -> tuple[str, bool] | None:
    for pattern, relation, reverse, type_a, type_b in RELATION_PATTERNS:
        if pattern.match(between) and (type_a is None or a["type"] in type_a) and (type_b is None or b["type"] in type_b):
            return relation, reverse
    return None


def _match_relation(sentence: str, a: dict, b: dict) -> tuple[str, bool] | None:
    between = _normalize_between(sentence[a["after"]:b["start"]])
    if len(between) > MAX_BETWEEN_CHARS:
        return None
    before = sentence[max(0, a["start"] - 20):a["start"]].lower().rstrip()
    if between == "với" and (before.endswith("so sánh") or before.endswith("so sánh giữa")):
        return "so_sánh_với", False
    if between == "và" and before.endswith("so sánh giữa"):
        return "so_sánh_với", False
    if between in ("do", "được") and PROPOSE_AFTER.match(sentence[b["after"]:].lower()):
        return "đề_xuất", True
    return _pattern_relation(between, a, b)


def _list_after(sentence: str, mentions: list[dict], j: int) -> list[dict]:
    """b và các thực thể liệt kê ngay sau nó: "B, C và D"."""
    targets = [mentions[j]]
    while j + 1 < len(mentions) and LIST_SEPARATOR.match(sentence[mentions[j]["after"]:mentions[j + 1]["start"]]):
        j += 1
        targets.append(mentions[j])
    return targets


def find_relations(sentence: str, mentions: list[dict], cooccurrence: bool = True) -> list[list[str]]:
    relations, linked, has_head = [], set(), set()

    def add(source_index, relation, reverse, j):
        a = mentions[source_index]
        for target in _list_after(sentence, mentions, j):
            source, dest = (target, a) if reverse else (a, target)
            relations.append([source["name"], relation, dest["name"]])
            linked.add(frozenset((id(a), id(target))))
            has_head.add(id(target))

    for i in range(len(mentions)):
        for j in range(i + 1, min(i + 4, len(mentions))):
            found = _match_relation(sentence, mentions[i], mentions[j])
            if found:
                add(i, *found, j)
                break
    # Chủ ngữ đầu câu dùng cho mệnh đề sau dấu phẩy / "và": "PhoBERT …, dựa trên RoBERTa và được dùng cho NER"
    if mentions and mentions[0]["start"] <= 30:
        for j in range(1, len(mentions)):
            if id(mentions[j]) in has_head:
                continue
            between = _normalize_between(sentence[mentions[j - 1]["after"]:mentions[j]["start"]])
            clause = re.search(r"(?:,|\bvà\b)\s*([^,]*)$", between)
            found = clause and _pattern_relation(clause.group(1).strip(), mentions[0], mentions[j])
            if found and not found[1]:
                add(0, found[0], False, j)
    if cooccurrence:  # chỉ cho cặp đứng sát nhau mà B chưa được mẫu nào nối tới
        for a, b in zip(mentions, mentions[1:]):
            between = sentence[a["after"]:b["start"]]
            if (frozenset((id(a), id(b))) not in linked and id(b) not in has_head and len(between.strip()) <= 40
                    and not LIST_SEPARATOR.match(between) and a["name"].lower() != b["name"].lower()):
                relations.append([a["name"], "liên_quan_đến", b["name"]])
    return relations


def extract_text(text: str, headings: set[str] = frozenset(), cooccurrence: bool = True) -> dict:
    """Một đoạn văn → {"entities": [[tên, LOẠI]], "relations": [[nguồn, quan_hệ, đích]]} (cùng dạng output LLM)."""
    entities, relations = {}, []
    for sentence in SENTENCE_SPLIT.split(nfc(text)):
        if not sentence.strip():
            continue
        mentions = find_entities(sentence, headings)
        for m in mentions:
            entities.setdefault(m["name"].lower(), [m["name"], m["type"]])
        relations.extend(find_relations(sentence, mentions, cooccurrence))
    return {"entities": list(entities.values()), "relations": relations}


def build_rule_graph(chunks: list, store, cooccurrence: bool = True, progress: bool = True) -> dict:
    """Trích xuất bằng luật cho từng chunk (mỗi chunk là một đơn vị → nguồn của cạnh chính xác tới chunk),
    gộp bằng aggregate() như bản LLM rồi ghi vào store. Trả thống kê."""
    chunks = [to_chunk(c) for c in chunks]
    headings = heading_words(c.text for c in chunks)
    iterator = chunks
    if progress:
        from tqdm import tqdm

        iterator = tqdm(chunks, desc="Trích xuất bằng luật")
    graph = aggregate([([chunk], extract_text(chunk.text, headings, cooccurrence)) for chunk in iterator])
    write_graph(store, graph)
    return graph["stats"]
