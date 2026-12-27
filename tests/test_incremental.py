import pytest
from incremental import Index, DOCS, load, full, canonical


def test_restore_and_replay():
    from incremental import ROOT
    if not (ROOT / "results/kg/chunks.jsonl").exists():
        pytest.skip("Requires private corpus chunks")
    docs=load()
    rows=[r for d,units in docs.items() if d not in DOCS for r in units]
    idx=Index()
    idx.add(rows)
    assert len(idx.seen)==794
    for doc in reversed(DOCS):
        touched=idx.add(docs[doc])
        assert 0<touched["edges"]<len(idx.raw)
        rows.extend(docs[doc])
        expected=canonical(full(rows))
        assert canonical(idx.snapshot())==expected
        assert idx.add(docs[doc])==dict(units=0,nodes=0,edges=0)
        assert canonical(idx.snapshot())==expected
    assert len(idx.nodes)==6519 and len(idx.seen)==843


def test_late_canonical_and_type_vote():
    def unit(i,name,kind):
        return i,dict(unit_id=str(i),chunk_ids=[str(i)],result=dict(
            entities=[[name,kind],["BERT","METHOD"]],relations=[[name,"uses","BERT"]]))
    batch=[unit(3,"SVM","METHOD"),unit(2,"Support Vector Machine","METHOD"),unit(1,"SVM","ORG")]
    idx=Index()
    for i,row in enumerate(batch):
        idx.add([row])
        assert canonical(idx.snapshot())==canonical(full(batch[:i+1]))
        assert len(idx.edges)==[1,1,2][i]
    with pytest.raises(ValueError):
        idx.add([unit(1,"OTHER","ORG")])
    assert canonical(idx.snapshot())==canonical(full(batch))


def test_atomic_mid_batch_and_resolve(monkeypatch):
    import incremental
    from copy import deepcopy
    def item(i):
        return i,dict(unit_id=str(i),chunk_ids=[str(i)],result=dict(
            entities=[["SVM","METHOD"],["BERT","METHOD"]],relations=[["SVM","uses","BERT"]]))
    idx=Index()
    idx.add([item(0)])
    before=deepcopy(vars(idx))
    with pytest.raises(KeyError):
        idx.add([item(1),(2,{"unit_id":"2"})])
    assert vars(idx)==before
    def fail(graph):
        raise RuntimeError("injected")
    with monkeypatch.context() as patch:
        patch.setattr(incremental,"resolve",fail)
        with pytest.raises(RuntimeError):
            idx.add([item(1)])
    assert vars(idx)==before
    idx.add([item(1)])
    assert canonical(idx.snapshot())==canonical(full([item(0),item(1)]))
