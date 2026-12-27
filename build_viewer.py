from pathlib import Path
import json

root = Path(__file__).resolve().parent
graph = json.loads((root/"results/kg/after.json").read_text(encoding="utf8"))
nodes = [[e["key"], e["name"], e["type"], e["aliases"]] for e in graph["entities"]]
ids = {e[0]: i for i,e in enumerate(nodes)}
edges = [[ids[e["source"]], ids[e["target"]], e["type"], e["weight"], e["chunk_ids"]] for e in graph["relations"]]
chunks = {c["chunk_id"]:[c["source"],c["page"],c["text"]] for c in map(json.loads,(root/"results/kg/chunks.jsonl").read_text(encoding="utf8").splitlines())}
assert len(ids)==6519 and len(edges)==8425
assert all(e[4] and all(cid in chunks for cid in e[4]) for e in edges)
data = json.dumps([nodes,edges,chunks],ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
(root/"results/kg/graph.html").write_text((root/"viewer.html").read_text(encoding="utf-8-sig").replace("/*DATA*/",data),encoding="utf8")

