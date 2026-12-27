from resolve_entities import baseline, resolve


def test_snapshot():
    before = baseline()
    after, audit, loops = resolve(before)
    assert (len(before["entities"]), len(before["relations"])) == (6686, 8492)
    assert (len(after["entities"]), len(after["relations"])) == (6519, 8425)
    assert len(loops) == 15
    old = {e["key"]: e for e in before["entities"]}
    new = {e["key"]: e for e in after["entities"]}
    assert old.keys() - new.keys() == {r["alias"] for r in audit}
    assert len(audit) == 167
    for row in audit:
        src, dst = old[row["alias"]], new[row["canonical"]]
        assert src["type"] == row["type"] and dst["type"] == row["canonical_type"]
        assert set(src["aliases"]) <= set(dst["aliases"])
        assert set(src["chunk_ids"]) <= set(dst["chunk_ids"])
        assert row["reason"] and row["chunk_ids"]
    assert sum(e["mentions"] for e in old.values()) == sum(e["mentions"] for e in new.values())
    assert sum(e["weight"] for e in before["relations"]) == sum(
        e["weight"] for e in after["relations"] + loops)
    for e in after["relations"]:
        assert e["source"] in new and e["target"] in new and e["source"] != e["target"]
    keymap = {r["alias"]: r["canonical"] for r in audit}
    originals = []
    for edge in after["relations"] + loops:
        originals.extend(edge["originals"])
        for old_edge in edge["originals"]:
            for field in ("source", "target"):
                key = old_edge[field]
                assert edge[field] == keymap.get(key, key)
            assert old_edge["type"] == edge["type"]
    def triple(e):
        return e["source"], e["type"], e["target"]
    assert sorted(originals, key=triple) == sorted(before["relations"], key=triple)
    assert resolve(after) == (after, [], [])
    assert {"bilstm", "long short-term memory", "gaussian naive bayes", "naive bayes"} <= new.keys()


def test_type_guard():
    graph = {"entities": [{"key": "cnn", "type": "ORG"},
                          {"key": "convolutional neural network", "type": "METHOD"}],
             "relations": []}
    assert resolve(graph) == (graph, [], [])


def test_redirect():
    graph = {"entities": [dict(key=k, type="METHOD", aliases=[k], chunk_ids=[k], mentions=1)
                          for k in ("svm", "support vector machine", "bert")],
             "relations": [dict(source=s, type="uses", target="bert", weight=2, chunk_ids=[s])
                           for s in ("svm", "support vector machine")]}
    after, _, _ = resolve(graph)
    assert after["relations"] == [dict(source="support vector machine", type="uses", target="bert",
                                       weight=4, chunk_ids=["support vector machine", "svm"],
                                       originals=graph["relations"])]


def test_review_cases():
    _, audit, _ = resolve(baseline())
    mapping = {r["alias"]: r["canonical"] for r in audit}
    for key in ["tf.idf", "tf–idf", "tfidf"]:
        assert mapping[key] == "tf-idf"
    assert mapping["f1"] == "f1-score"
    assert mapping["decision trees"] == "decision tree"
    assert mapping["mạng gru"] == "gated recurrent unit"
    assert mapping["k-nearest neighbor"] == "k-nearest neighbors"
    assert not mapping.keys() & {"accuracy", "precision", "độ chính xác", "dt", "transformers",
                                 "mạng nơ-ron", "tập dữ liệu kiểm tra", "w−1", "w1"}
