"""python -m src.evaluation.offline — chỉ dùng BGE-M3 trong cache cục bộ."""
import os
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from src.evaluation.metrics import evidence_hit, source_metrics
from src.evaluation.questions import load_questions
from src.text import words

METHODS = ("Naive RAG", "RAG + Re-ranking", "GraphRAG")
OUT = Path("results/bo_sung_offline")


def encode(questions):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3", local_files_only=True)
    return model.encode([q["question"] for q in questions], normalize_embeddings=True)


def bm25(chunks, questions):
    docs = [Counter(words(c["text"])) for c in chunks]
    lengths = np.array([sum(d.values()) for d in docs])
    norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
    scores = {}
    for q in questions:
        total = np.zeros(len(docs))
        for term in dict.fromkeys(words(q["question"])):
            if term not in scores:
                tf = np.array([d[term] for d in docs])
                df = np.count_nonzero(tf)
                idf = np.log1p((len(docs) - df + 0.5) / (df + 0.5))
                scores[term] = idf * tf * 2.2 / (tf + norm)
            total += scores[term]
        yield total


def rankings(dense, lexical):
    a, b = (np.argsort(-s, kind="stable") for s in (dense, lexical))
    fusion = np.zeros(len(a))
    for order in (a, b):
        for rank, i in enumerate(order[:50], 1):
            fusion[i] += 1 / (60 + rank)
    return {"Dense": a, "BM25": b, "RRF": a[np.argsort(-fusion[a], kind="stable")]}


def score(q, chunks):
    result = {"chunks": chunks, "contexts": [c.get("text", "") for c in chunks]}
    files = {s for s, _ in q["sources"]}
    return {"type": q["type"], **source_metrics(result, q["sources"]),
            "all_files": float(files <= {c["source"] for c in chunks}) if files else None,
            "evidence_hit": evidence_hit(result, q["evidence"])}


def saved(questions):
    groups = {m: {} for m in METHODS}
    with open("results/thi_nghiem/cau_tra_loi.jsonl", encoding="utf8") as stream:
        for row in map(json.loads, stream):
            method, key = row["method"], row["question_id"]
            if method not in groups:
                continue
            if key in groups[method] or row["question"] != questions[key]["question"]:
                raise ValueError(key)
            item = score(questions[key], row["chunks"])
            if not row["chunks"]:
                item.update(source_hit=row["source_hit"], source_recall=None, all_sources_hit=None, all_files=None)
            item["evidence_hit"] = row["evidence_hit"]
            groups[method][key] = item
    if any(set(group) != set(questions) for group in groups.values()):
        raise ValueError("Thiếu câu trả lời đã lưu")
    return groups


def compute(questions, vectors):
    with open("data/index/chunks.jsonl", encoding="utf8") as stream:
        chunks = list(map(json.loads, stream))
    dense = vectors @ np.load("data/index/vectors.npy").T
    groups = saved({q["id"]: q for q in questions})
    for q, d, b in zip(questions, dense, bm25(chunks, questions), strict=True):
        for method, order in rankings(d, b).items():
            for k in (5, 12):
                group = groups.setdefault(f"{method}@{k}", {})
                group[q["id"]] = score(q, [chunks[i] for i in order[:k]])
    return groups


def table(groups):
    rows = []
    for method, group in groups.items():
        for kind in ("all", "multi-hop", "single-hop", "global"):
            items = [r for r in group.values() if kind == "all" or r["type"] == kind]
            row = dict(method=method, type=kind, n=len(items))
            for key in ("evidence_hit", "source_hit", "source_recall", "all_sources_hit", "all_files"):
                values = [r[key] for r in items if r[key] is not None]
                row[key] = round(mean(values), 3) if values else None
                row["n_" + key] = len(values)
            rows.append(row)
    return rows


def write_report(groups):
    rows = table(groups)
    lines = [
        "# Truy hồi ngoại tuyến trên 130 câu", "",
        "Ba phương pháp chính dùng kết quả đã lưu trong results/thi_nghiem/cau_tra_loi.jsonl. "
        "Các hàng @k chỉ đo truy hồi. BM25 và RRF là đối chứng phụ. Không sinh hay chấm câu trả lời.",
        "",
        "Dense dùng BGE-M3 cục bộ và tích vô hướng với data/index/vectors.npy. "
        "BM25 dùng âm tiết NFC viết thường, mỗi từ truy vấn tính một lần, k1=1,2 và b=0,75. "
        "RRF cộng 1/(60 + hạng) từ 50 đoạn đầu mỗi danh sách, ưu tiên Dense khi bằng điểm.",
        "",
        "Bằng chứng đo khớp chuỗi trên 118 câu có nhãn. Có ít nhất một nguồn dùng 125 câu có nguồn chuẩn. "
        "Tỷ lệ nguồn tìm được là trung bình phần nguồn chuẩn khớp trên mỗi câu. Đủ mọi nguồn yêu cầu khớp "
        "cả trang nếu có. Đủ mọi tệp bỏ qua trang để so với audit 04.",
        "",
        "N mới là mẫu số của hai chỉ số mới và đủ mọi tệp. GraphRAG thiếu chi tiết nguồn cho m028, g003, "
        "g009 nên chỉ giữ số có ít nhất một nguồn và bằng chứng đã lưu cho các câu này. "
        "JSON ghi mẫu số riêng cho từng cột.",
    ]
    keys = ("method", "n", "evidence_hit", "source_hit", "n_source_recall", "source_recall",
            "all_sources_hit", "all_files")
    for kind in ("all", "multi-hop", "single-hop", "global"):
        lines.extend(["", f"## {kind}", "",
                      "| Phương pháp | N | Bằng chứng | Có ít nhất một nguồn | N mới | Tỷ lệ nguồn tìm được | Đủ mọi nguồn | Đủ mọi tệp |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for row in rows:
            if row["type"] == kind:
                lines.append("| " + " | ".join(str(row[k]) if row[k] is not None else "—" for k in keys) + " |")
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "bao_cao.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (OUT / "bao_cao.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    questions = load_questions()
    if len(questions) != 130:
        raise ValueError("Cần đúng bộ 130 câu")
    write_report(compute(questions, encode(questions)))
