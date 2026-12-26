"""Tìm thực thể chung chung ("nghiên cứu", "tài liệu", "mô hình"…) để không dùng làm điểm xuất phát trên đồ thị.

Tiêu chí tính từ kho tài liệu, KHÔNG dựa vào bộ câu hỏi đánh giá (tránh chỉnh theo đề):
  - tên xuất hiện trong ít nhất GENERIC_DOC_RATIO số tài liệu → không giúp phân biệt tài liệu nào với tài liệu nào
    (cùng ý tưởng với IDF);
  - và phần lớn lần xuất hiện viết thường → là từ thường, không phải tên riêng (PhoBERT, SVM, Hà Nội được giữ lại).
Tên chỉ có một ký tự cũng bị loại.
"""
import re
from collections import defaultdict

from src import config
from src.text import nfc, words

_WORD = re.compile(r"\w+")


def generic_entity_keys(entities: list[dict], chunks, doc_ratio: float | None = None) -> set[str]:
    """entities: [{"key", "name"}]; chunks: các đoạn có .source và .text. Trả tập key của thực thể chung chung."""
    doc_ratio = config.GENERIC_DOC_RATIO if doc_ratio is None else doc_ratio
    names = {}  # chuỗi từ của tên → các key
    generic = set()
    for entity in entities:
        tokens = tuple(words(entity["name"]))
        if len("".join(tokens)) <= 1:
            generic.add(entity["key"])
        else:
            names.setdefault(tokens, []).append(entity["key"])
    if not names:
        return generic

    lengths = sorted({len(tokens) for tokens in names})
    docs, total, lower = defaultdict(set), defaultdict(int), defaultdict(int)
    sources = set()
    for chunk in chunks:
        sources.add(chunk.source)
        original = _WORD.findall(nfc(chunk.text))
        tokens = [t.lower() for t in original]
        for n in lengths:
            for i in range(len(tokens) - n + 1):
                gram = tuple(tokens[i:i + n])
                if gram in names:
                    docs[gram].add(chunk.source)
                    total[gram] += 1
                    lower[gram] += original[i][0].islower()
    for gram, found in docs.items():
        if len(found) >= doc_ratio * len(sources) and lower[gram] / total[gram] >= 0.5:
            generic.update(names[gram])
    return generic
