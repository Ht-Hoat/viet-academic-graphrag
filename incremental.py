"""In-memory, append-only graph updates from cached extraction units."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from resolve_entities import resolve
from src.graph.extract import aggregate, clean_extraction, entity_key

ROOT = Path(__file__).resolve().parent
DOCS = ["pl02_phan_loai_web.pdf", "ne02_ner_hue.pdf", "ne01_ner_crf.pdf"]


def load():
    def rows(file):
        return map(json.loads,(ROOT/file).read_text(encoding="utf8").splitlines())
    sources={c["chunk_id"]:c["source"] for c in rows("results/kg/chunks.jsonl")}
    docs=defaultdict(list)
    for i,row in enumerate(rows("data/graph/extractions.jsonl")):
        source,={sources[c] for c in row["chunk_ids"]}
        docs[source].append((i,row))
    return docs


def triple(e):
    return e["source"],e["type"],e["target"]


def full(batch):
    units=[([SimpleNamespace(id=i,text="",source=None,page=None) for i in r["chunk_ids"]],r["result"])
           for _,r in sorted(batch,key=lambda x:x[0])]
    return resolve(aggregate(units))


class Index:
    def __init__(self):
        self.seen={}
        self.votes=defaultdict(list)
        self.raw={}
        self.incident=defaultdict(set)
        self.nodes={}
        self.edges={}
        self.audit={}
        self.mapped={}
        self.family={}
        with (ROOT/"er_rules.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                group=self.family.setdefault(r["canonical"],{r["canonical"]})
                group.add(r["alias"])
                self.family[r["alias"]]=group

    def family_of(self,k):
        return self.family.get(k,{k})

    def add(self,batch):
        fresh={}
        for pos,row in batch:
            uid=row["unit_id"]
            previous=self.seen.get(uid,fresh.get(uid))
            if previous is None:
                fresh[uid]=(pos,row)
            elif previous!=(pos,row):
                raise ValueError("Changed extraction under existing unit ID")
        if not fresh:
            return dict(units=0,nodes=0,edges=0)
        # Copy-on-write. Publish only after all votes and ER changes succeed.
        staged = object.__new__(Index)
        staged.__dict__ = {k:v.copy() for k,v in vars(self).items()}
        result = staged._apply(fresh)
        self.__dict__ = staged.__dict__
        return result

    def _apply(self,fresh):
        dirty=set()
        for pos,row in fresh.values():
            data=clean_extraction(row["result"])
            ids=row["chunk_ids"]
            for ent in data["entities"]:
                k=entity_key(ent["name"])
                self.votes[k] = self.votes[k] + [(pos,ent,ids)]
                dirty.update(self.family_of(k))
            for rel in data["relations"]:
                a,r,b=entity_key(rel["source"]),rel["relation"],entity_key(rel["target"])
                key=a,r,b
                record=self.raw[key]=self.raw.get(key,dict(source=a,type=r,target=b,weight=0,chunk_ids=[])).copy()
                record["weight"]+=1
                record["chunk_ids"]=sorted(set(record["chunk_ids"]).union(ids))
                self.incident[a] = self.incident[a] | {key}
                self.incident[b] = self.incident[b] | {key}
                dirty.update(self.family_of(a))
                dirty.update(self.family_of(b))
        # Recompute entire alias families, including old edges that may change destination.
        affected={t for k in dirty for t in self.incident.get(k,())}
        context=dirty.copy()
        for a,r,b in affected:
            context.update(self.family_of(a))
            context.update(self.family_of(b))
            self.edges.pop(self.mapped.get((a,r,b)),None)
        local=[]
        for k in sorted(context):
            if k not in self.votes: continue
            names,types,ids=Counter(),Counter(),set()
            for _,e,cids in sorted(self.votes[k],key=lambda x:x[0]):
                names[e["name"]]+=1
                if not e["inferred"]: types[e["type"]]+=1
                ids.update(cids)
            local.append(dict(key=k,name=names.most_common(1)[0][0],
                              type=types.most_common(1)[0][0] if types else "CONCEPT",
                              aliases=sorted(names),mentions=sum(names.values()),chunk_ids=sorted(ids)))
        graph,audit,loops=resolve(dict(entities=local,relations=[self.raw[t] for t in sorted(affected)]))
        for k in dirty:
            self.nodes.pop(k,None)
            self.audit.pop(k,None)
        self.nodes.update((n["key"],n) for n in graph["entities"] if n["key"] in dirty)
        self.audit.update((a["alias"],a) for a in audit if a["alias"] in dirty)
        for edge in graph["relations"]+loops:
            key=triple(edge)
            self.edges[key]=edge
            for original in edge["originals"]:
                self.mapped[triple(original)]=key
        self.seen.update(fresh)
        return dict(units=len(fresh),nodes=len(dirty & self.votes.keys()),edges=len(affected))

    def snapshot(self):
        loops,edges=[],[]
        for (a,_,b),record in self.edges.items():
            (loops if a==b else edges).append(record)
        return dict(entities=list(self.nodes.values()),relations=edges),list(self.audit.values()),loops


def canonical(result):
    graph,audit,loops=result
    def ordered(edges):
        return [dict(e,originals=sorted(e["originals"],key=triple)) for e in sorted(edges,key=triple)]
    return dict(nodes=sorted(graph["entities"],key=lambda e:e["key"]),edges=ordered(graph["relations"]),
                audit=sorted(audit,key=lambda r:r["alias"]),loops=ordered(loops))


def main():
    docs=load()
    base=[row for name,doc in docs.items() if name not in DOCS for row in doc]
    times=[]
    for trial in range(5):
        index=Index()
        batch=base.copy()
        index.add(base)
        if not trial:
            assert canonical(index.snapshot())==canonical(full(batch))
            print("base",len(index.nodes),len(index.snapshot()[0]["relations"]))
        run=[]
        for name in DOCS:
            batch.extend(docs[name])
            t=perf_counter()
            touched=index.add(docs[name])
            dt=perf_counter()-t
            t=perf_counter()
            reference=full(batch)
            rebuild=perf_counter()-t
            t=perf_counter()
            snap=index.snapshot()
            snapshot_ms=(perf_counter()-t)*1000
            assert canonical(snap)==canonical(reference)
            duplicate=index.add(docs[name])
            assert not duplicate["units"] and canonical(index.snapshot())==canonical(reference)
            run.append(dict(doc=name,**touched,total_nodes=len(index.nodes),total_edges=len(reference[0]["relations"]),
                            snapshot_ms=snapshot_ms,update_ms=dt*1000,full_ms=rebuild*1000))
        times.append(run)
    result=canonical(index.snapshot())
    for key,file in [("nodes","entities"),("edges","relations")]:
        old=json.loads((ROOT/"results/kg/after.json").read_text(encoding="utf8"))
        assert result[key]==canonical((old,[],[]))[key]
    for j in range(3):
        print(times[0][j]["doc"],[round(median(r[j][k] for r in times),2) for k in ("update_ms","full_ms")])
    (ROOT/"results/kg/incremental_times.json").write_text(json.dumps(times,indent=2),encoding="utf8")
    (ROOT/"results/kg/incremental_graph.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    main()
