"""Chia đồ thị thành các cụm (cộng đồng) bằng thuật toán Leiden rồi tóm tắt từng cụm — nguyên liệu cho Global search.

Leiden tìm cách chia các thực thể thành nhóm sao cho cạnh bên trong nhóm dày đặc, cạnh giữa các nhóm thưa
(tối đa hoá modularity). Mỗi cụm thường ứng với một chủ đề trong kho tài liệu (VD "mô hình tiền huấn luyện
cho tiếng Việt"). LLM viết một bản tóm tắt cho mỗi cụm; câu hỏi tổng quan được trả lời từ các bản tóm tắt này.
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from src import config
from src.data.chunker import source_label
from src.llm import call_llm, parse_json

COMMUNITY_PROMPT = """Bạn đang viết báo cáo tóm tắt cho một cụm tri thức trích từ kho tài liệu học thuật.

Các thực thể trong cụm:
{entities}

Các quan hệ:
{relations}

Trích đoạn tài liệu liên quan:
{excerpts}

Chỉ dựa trên thông tin trên, viết bằng tiếng Việt và trả về JSON:
{{"title": "tên chủ đề của cụm, tối đa 10 từ", "summary": "3-6 câu: chủ đề chính, các thực thể quan trọng và mối liên hệ giữa chúng"}}"""


def detect_communities(entity_keys: list[str], edges: list[tuple[str, str, float]],
                       resolution: float | None = None, min_size: int | None = None, seed: int = 42) -> dict[str, int]:
    """Leiden trên đồ thị vô hướng có trọng số. Trả entity key → id cụm; chỉ giữ cụm ≥ min_size thực thể,
    id đánh số theo kích thước giảm dần. Chưa cài leidenalg thì dùng Louvain của networkx (cùng họ thuật toán)."""
    resolution = config.LEIDEN_RESOLUTION if resolution is None else resolution
    min_size = config.MIN_COMMUNITY_SIZE if min_size is None else min_size
    if not entity_keys:
        return {}
    index = {key: i for i, key in enumerate(entity_keys)}
    pairs, weights = [], []
    for source, target, weight in edges:
        if source in index and target in index and source != target:
            pairs.append((index[source], index[target]))
            weights.append(float(weight or 1))

    try:
        import igraph as ig
        import leidenalg

        graph = ig.Graph(n=len(entity_keys), edges=pairs, directed=False)
        graph.es["weight"] = weights
        graph.simplify(combine_edges={"weight": "sum"})
        partition = leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                             resolution_parameter=resolution, seed=seed)
        groups = [list(group) for group in partition]
    except ImportError:
        import networkx as nx

        graph = nx.Graph()
        graph.add_nodes_from(range(len(entity_keys)))
        for (a, b), w in zip(pairs, weights):
            graph.add_edge(a, b, weight=graph.get_edge_data(a, b, {"weight": 0})["weight"] + w)
        groups = [list(group) for group in nx.community.louvain_communities(graph, resolution=resolution, seed=seed)]

    groups = sorted((sorted(g) for g in groups if len(g) >= min_size), key=lambda g: (-len(g), g))
    return {entity_keys[v]: cid for cid, group in enumerate(groups) for v in group}


def fallback_summary(members: list[dict], relations: list[dict]) -> dict:
    """Tóm tắt không cần LLM: liệt kê thực thể chính và quan hệ — dùng khi LLM lỗi hoặc chạy --no-llm."""
    title = ", ".join(m["name"] for m in members[:3])
    lines = [f"{r['source_name']} {r['type'].replace('_', ' ')} {r['target_name']}" for r in relations[:10]]
    summary = f"Cụm gồm {len(members)} thực thể, nổi bật: {', '.join(m['name'] for m in members[:8])}."
    if lines:
        summary += " Quan hệ chính: " + "; ".join(lines) + "."
    return {"title": title, "summary": summary}


def build_communities(store, llm=None, path=None, max_entities: int = 30, max_relations: int = 40,
                      max_excerpts: int = 3, progress: bool = True) -> list[dict]:
    """Chạy Leiden, tóm tắt từng cụm bằng LLM (dùng lại tóm tắt cũ nếu nội dung cụm không đổi), lưu JSON + store."""
    path = Path(path or config.COMMUNITIES_FILE)
    previous = {}
    if path.exists():
        previous = {c["content_hash"]: c for c in json.loads(path.read_text(encoding="utf-8"))}

    entity_keys = [row["key"] for row in store.entity_index()]
    assignment = detect_communities(entity_keys, store.fetch_edges())
    groups = defaultdict(list)
    for key, cid in assignment.items():
        groups[cid].append(key)

    community_ids = sorted(groups)
    if progress:
        from tqdm import tqdm

        community_ids = tqdm(community_ids, desc="Tóm tắt cộng đồng")
    communities = []
    for cid in community_ids:
        member_keys = sorted(groups[cid])
        members = store.entities_by_keys(member_keys)[:max_entities]
        relations = store.relations_among(member_keys, max_relations)
        excerpts = store.chunks_for_entities(member_keys, max_excerpts)
        content_hash = hashlib.sha1(json.dumps(
            [member_keys, [(r["source"], r["type"], r["target"]) for r in relations]], ensure_ascii=False
        ).encode("utf-8")).hexdigest()[:16]

        report = previous.get(content_hash)
        if report is not None and llm is not None and report.get("generated_by") != "llm":
            report = None  # tóm tắt cũ là bản dự phòng (--no-llm) → tạo lại bằng LLM
        if report is None:
            report = dict(fallback_summary(members, relations), generated_by="fallback")
            if llm is not None:
                prompt = COMMUNITY_PROMPT.format(
                    entities="\n".join(f"- {m['name']} ({m['type']})" for m in members),
                    relations="\n".join(f"- {r['source_name']} --({r['type']})--> {r['target_name']}"
                                        for r in relations) or "(không có)",
                    excerpts="\n\n".join(f"[{source_label(e['source'], e['page'])}] {e['text'][:500]}"
                                         for e in excerpts),
                )
                try:
                    parsed = parse_json(call_llm(llm, prompt, throttle=True)) or {}
                    if parsed.get("summary"):
                        report = {"title": str(parsed.get("title") or report["title"]),
                                  "summary": str(parsed["summary"]), "generated_by": "llm"}
                except Exception as exc:
                    print(f"Lỗi tóm tắt cộng đồng {cid}, dùng tóm tắt dự phòng: {exc}", file=sys.stderr)

        communities.append({
            "id": cid,
            "title": report["title"],
            "summary": report["summary"],
            "generated_by": report.get("generated_by", "fallback"),
            "size": len(member_keys),
            "member_keys": member_keys,
            "members": [{"key": m["key"], "name": m["name"], "type": m["type"]} for m in members],
            "relations": [{"source": r["source"], "type": r["type"], "target": r["target"]} for r in relations],
            "sources": sorted({source_label(e["source"], e["page"]) for e in excerpts}),
            "content_hash": content_hash,
        })

    store.set_communities(assignment, communities)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(communities, ensure_ascii=False, indent=2), encoding="utf-8")
    return communities


def load_communities(path=None) -> list[dict]:
    path = Path(path or config.COMMUNITIES_FILE)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
