from resolve_entities import baseline, resolve
from xml.etree import ElementTree

from graph_structure import bins, describe, figure


def test_parallel_reciprocal_and_isolate():
    data = dict(entities=[dict(key=k, name=k, type="X") for k in "abc"],
                relations=[dict(source=a, target=b, type=t) for a, b, t in
                           [("a", "b", "x"), ("a", "b", "y"), ("b", "a", "x")]])
    s = describe(data)
    assert (s["triples"], s["pairs"], s["density"]) == (3, 2, 1/3)
    assert s["degrees"] == {0: 1, 2: 2}
    assert s["component_sizes"] == {1: 1, 2: 1}
    assert s["isolates"] == ["c"]


def test_snapshots():
    before = baseline()
    after = resolve(before)[0]
    for label, expected in [("before", (6686, 8492, 8217, 1223, 851)),
                            ("after", (6519, 8425, 8118, 1197, 831))]:
        s = describe(before if label == "before" else after)
        assert (s["nodes"], s["triples"], s["pairs"], s["components"], len(s["isolates"])) == expected
        assert sum(s["entity_types"].values()) == sum(bins(s).values()) == s["nodes"]
        assert sum(s["relation_types"].values()) == s["triples"]
        assert sum(k*v for k,v in s["degrees"].items()) == 2*s["pairs"]
        assert sum(k*v for k,v in s["component_sizes"].items()) == s["nodes"]
        assert s["top"][0]["degree"] == max(s["degrees"])
        ElementTree.fromstring(figure({k: [v,v] for k,v in bins(s).items()}))
