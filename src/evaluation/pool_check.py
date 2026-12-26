"""Đo bằng chứng có trong tập ứng viên, trước khi re-rank và không sinh câu trả lời.

Trả lời hai câu hỏi:
  - cùng 30 ứng viên, thay 10 đoạn vector bằng đoạn từ đồ thị thì được hay mất bằng chứng?
  - đoạn từ đồ thị có mang về bằng chứng nào mà top-50 vector chưa có không?
"""
from concurrent.futures import ThreadPoolExecutor

from src import config
from src.evaluation.metrics import evidence_hit, source_hit

LABELS = {"vector5": "Vector 5", "vector12": "Vector 12", "vector30": "Vector 30", "vector50": "Vector 50",
          "graph30": "Vector 20 + đồ thị 10", "vector50_graph": "Vector 50 + đồ thị 10"}


def _score(chunks, question) -> dict:
    result = {"contexts": [c.text for c in chunks], "chunks": [{"source": c.source, "page": c.page} for c in chunks],
              "sources": ["-"]}
    return {"evidence": evidence_hit(result, question["evidence"]), "source": source_hit(result, question["sources"])}


def check_pools(pipelines: dict, questions: list[dict]) -> list[dict]:
    store = pipelines["naive"].vectorstore
    with ThreadPoolExecutor(max_workers=4) as workers:  # phân tích câu hỏi (gọi LLM) song song, kết quả được nhớ lại
        list(workers.map(lambda q: pipelines["graph30"].graph.analyze(q["question"]), questions))
    rows = []
    for q in questions:
        top50 = [c for c, _ in store.search(q["question"], k=config.TOP_K_RETRIEVE)]
        pool = pipelines["graph30"].pool(q["question"])
        added = [c for c in pool["chunks"] if c.id in set(pool["graph_ids"])]
        known = {c.id for c in top50}
        sets = {"vector5": top50[:5], "vector12": top50[:12], "vector30": top50[:30], "vector50": top50,
                "graph30": pool["chunks"], "vector50_graph": top50 + [c for c in added if c.id not in known]}
        rows.append({"id": q["id"], "type": q["type"], "seeds": [s["name"] for s in pool["seeds"]],
                     "graph_added": len(added), "graph_outside_top50": sum(c.id not in known for c in added),
                     "graph_only_evidence": _score(added, q)["evidence"],
                     "pools": {name: _score(chunks, q) for name, chunks in sets.items()}})
    return rows


def pool_table(rows: list[dict]) -> str:
    groups = [("tất cả", rows), *((t, [r for r in rows if r["type"] == t]) for t in config.QUESTION_TYPES)]
    lines = ["| Tập ứng viên | " + " | ".join(f"{name} ({len(items)})" for name, items in groups) + " |",
             "|" + "---|" * (len(groups) + 1)]
    for metric, title in (("evidence", "bằng chứng"), ("source", "đúng nguồn")):
        for key, label in LABELS.items():
            cells = []
            for _, items in groups:
                values = [r["pools"][key][metric] for r in items if r["pools"][key][metric] is not None]
                cells.append(f"{sum(values) / len(values):.3f}" if values else "—")
            lines.append(f"| {label} — {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
