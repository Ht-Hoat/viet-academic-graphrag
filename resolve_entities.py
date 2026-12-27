"""Offline resolution over the existing aggregate schema."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from src.graph.extract import aggregate

ROOT = Path(__file__).resolve().parent


def baseline():
    units = []
    with (ROOT / "data/graph/extractions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            # Empty text triggers aggregate's unit-level citation fallback.
            unit = [SimpleNamespace(id=i, text="", source=None, page=None)
                    for i in row["chunk_ids"]]
            units.append((unit, row["result"]))
    graph = aggregate(units)
    return {k: graph[k] for k in ("entities", "relations")}


def resolve(graph):
    nodes = {e["key"]: e for e in graph["entities"]}
    with (ROOT / "er_rules.csv").open(encoding="utf-8-sig") as stream:
        rules = list(csv.DictReader(stream))
    aliases = {r["alias"] for r in rules}
    if len(aliases) != len(rules) or aliases.intersection(r["canonical"] for r in rules):
        raise ValueError("Duplicate or chained aliases")

    mapping, audit = {}, []
    for r in rules:
        a, b = r["alias"], r["canonical"]
        if a not in nodes or b not in nodes:
            continue
        if nodes[a]["type"] != r["type"] or nodes[b]["type"] != r["canonical_type"]:
            continue
        mapping[a] = b
        audit.append(dict(r, mentions=nodes[a]["mentions"],
                          aliases=json.dumps(nodes[a]["aliases"], ensure_ascii=False),
                          chunk_ids=" ".join(nodes[a]["chunk_ids"])))

    merged = {k: dict(e) for k, e in nodes.items() if k not in mapping}
    for a, b in mapping.items():
        merged[b]["mentions"] += nodes[a]["mentions"]
        for field in ("aliases", "chunk_ids"):
            merged[b][field] = sorted(set(merged[b][field]).union(nodes[a][field]))

    edges = {}
    for edge in graph["relations"]:
        s, t = (mapping.get(edge[k], edge[k]) for k in ("source", "target"))
        key = s, edge["type"], t
        if key not in edges:
            edges[key] = dict(edge, source=s, target=t, originals=[])
        else:
            edges[key]["weight"] += edge["weight"]
            edges[key]["chunk_ids"] = sorted(set(edges[key]["chunk_ids"]).union(edge["chunk_ids"]))
        # Keep each baseline triple and its own evidence, even for loops.
        edges[key]["originals"].extend(edge.get("originals", [edge]))
    loops, relations = [], []
    for edge in edges.values():
        if edge["source"] == edge["target"]:
            loops.append(edge)
        else:
            relations.append(edge)
    return {"entities": list(merged.values()), "relations": relations}, audit, loops


def main():
    before = baseline()
    after, audit, loops = resolve(before)
    out = ROOT / "results/kg"
    out.mkdir(parents=True, exist_ok=True)
    (out / "loops.json").write_text(json.dumps(loops, ensure_ascii=False, indent=2), encoding="utf8")
    stats = {"loops": len(loops)}
    for label, graph in (("before", before), ("after", after)):
        stats[label] = {k: len(v) for k, v in graph.items()}
        (out / f"{label}.json").write_text(json.dumps(graph, ensure_ascii=False), encoding="utf8")
    with (out / "mapping.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["type", "alias", "canonical", "reason", "canonical_type",
                                                "mentions", "aliases", "chunk_ids"])
        writer.writeheader()
        writer.writerows(audit)
    stats["merges"] = len(audit)
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats)


if __name__ == "__main__":
    main()

