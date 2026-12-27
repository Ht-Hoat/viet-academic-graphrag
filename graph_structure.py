"""Offline structural comparison of the two ER snapshots."""
import json
from collections import Counter
from pathlib import Path
from html import escape

import networkx as nx

OUT = Path(__file__).resolve().parent / "results/kg"


def describe(data):
    nodes = {e["key"]: e for e in data["entities"]}
    edges = data["relations"]
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    for e in edges:
        a, b = e["source"], e["target"]
        if a == b or a not in nodes or b not in nodes:
            raise ValueError((a, b))
        g.add_edge(a, b)
    sizes = sorted(map(len, nx.weakly_connected_components(g)), reverse=True)
    degrees = dict(g.degree())
    return dict(nodes=len(nodes), triples=len(edges), pairs=g.number_of_edges(),
                density=nx.density(g), mean_degree=sum(degrees.values()) / max(len(nodes), 1),
                components=len(sizes), largest=max(sizes, default=0),
                isolates=list(sorted(nx.isolates(g))),
                component_sizes=dict(sorted(Counter(sizes).items())),
                degrees=dict(sorted(Counter(degrees.values()).items())),
                entity_types=dict(Counter(e["type"] for e in nodes.values())),
                relation_types=dict(Counter(e["type"] for e in edges)),
                top=[dict(key=k, name=nodes[k]["name"], type=nodes[k]["type"],
                          degree=degrees[k], incoming=g.in_degree(k), outgoing=g.out_degree(k))
                     for k in sorted(nodes, key=lambda k: (-degrees[k], k))[:10]])


def bins(stats):
    lower = [0, 1, 2, 3, 5, 10, 20, 50, 100]
    labels = ["0", "1", "2", "3–4", "5–9", "10–19", "20–49", "50–99", "≥100"]
    return {label: sum(v for k, v in stats["degrees"].items() if lo <= k < hi)
            for label, lo, hi in zip(labels, lower, lower[1:] + [float("inf")])}


def figure(rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="680" viewBox="0 0 1000 680">',
           '<rect width="100%" height="100%" fill="#f7fafc"/>',
           '<g font-family="Arial,sans-serif" fill="#172e46" font-size="18">']
    def label(x, y, value, size=18):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(value))}</text>')
    label(42, 50, "Phân bố bậc của thực thể", 31)
    label(42, 84, "Bậc vào + bậc ra", 17)
    colors = ["#355985", "#008477"]
    for i, title in enumerate(["Trước hợp nhất", "Sau hợp nhất"]):
        x = 575 + i * 200
        svg.append(f'<rect x="{x}" y="34" width="16" height="16" fill="{colors[i]}"/>')
        label(x + 24, 49, title)
    peak = max(max(vals) for vals in rows.values())
    for j, (key, values) in enumerate(rows.items()):
        y = 113 + j * 59
        label(42, y + 27, key)
        for i, v in enumerate(values):
            w = 740 * v / max(1, peak)
            svg.append(f'<rect x="135" y="{y+i*21}" width="{w:.2f}" height="17" fill="{colors[i]}"/>')
            label(144 + w, y + i*21 + 15, v, 16)
    label(42, 660, "Số nút theo nhóm bậc trên đồ thị có hướng, mỗi cặp có thứ tự chỉ tính một lần.", 16)
    return "\n".join(svg + ["</g></svg>"])


def main():
    stats = {k: describe(json.loads((OUT / f"{k}.json").read_text(encoding="utf8")))
             for k in ("before", "after")}
    (OUT / "structure.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8")
    snapshots = list(stats.values())
    lines = ["# Cấu trúc đồ thị trước và sau hợp nhất", "",
             "Hai mốc chưa lọc ngữ nghĩa toàn bộ. Đếm cạnh theo bộ ba có hướng, không nhân trọng số. "
             "Để tính bậc và mật độ, chỉ đếm một lần mỗi cặp nguồn → đích dù có nhiều loại quan hệ. "
             "Mật độ bằng số cặp chia cho n(n−1). Bậc là tổng bậc vào và ra. Thành phần liên thông yếu bỏ qua hướng và tính cả nút cô lập. "
             "Các cạnh tự nối sau hợp nhất nằm riêng trong loops.json.", ""]
    def table(title, rows):
        lines.extend([f"## {title}", "", "| Chỉ tiêu | Trước | Sau |", "|---|---:|---:|"])
        lines.extend(f"| {k} | {a} | {b} |" for k, (a, b) in rows.items())
        lines.append("")
    fields = dict(nodes="Nút", triples="Cạnh", pairs="Cặp có hướng", density="Mật độ",
                  mean_degree="Bậc trung bình", components="Thành phần liên thông yếu",
                  largest="Số nút trong thành phần lớn nhất")
    rows = {label: [f"{s[k]:.8f}" if isinstance(s[k], float) else s[k] for s in snapshots]
            for k, label in fields.items()}
    rows["Nút cô lập"] = [len(s["isolates"]) for s in snapshots]
    table("Tổng quan", rows)
    grouped = [bins(s) for s in snapshots]
    degree_rows = {k: [d[k] for d in grouped] for k in grouped[0]}
    table("Số nút theo bậc", degree_rows)
    (OUT / "degrees.svg").write_text(figure(degree_rows), encoding="utf8")
    lines.extend(["![Phân bố bậc](degrees.svg)", ""])
    for title, s in zip(["Trước", "Sau"], snapshots):
        lines.extend([f"## {title} hợp nhất · 10 nút bậc cao nhất", "",
                      "| Thực thể | Loại | Vào | Ra | Tổng |", "|---|---|---:|---:|---:|"])
        for e in s["top"]:
            lines.append("| {name} | {type} | {incoming} | {outgoing} | {degree} |".format(**e))
        lines.append("")
    for k, title in [("entity_types", "Nút theo loại"), ("relation_types", "Cạnh theo loại")]:
        table(title, {t: [s[k].get(t, 0) for s in snapshots]
                      for t in sorted(set(stats["before"][k]) | set(stats["after"][k]))})
    lines.append("""## Phát hiện từ thử nghiệm lọc ngữ nghĩa

| Mô hình | Khớp nhãn | Cạnh sai lọt qua | Cạnh đúng bị bác |
|---|---:|---:|---:|
| GPT-4o-mini | 38/55 | 10/14 | 7/41 |
| GPT-4.1 | 44/55 | 1/14 | 10/41 |

Một tác tử AI Claude chấm 60 cạnh, trong đó 55 cạnh có nhãn rõ. Trên 55 cạnh này, GPT-4.1 để lọt ít hơn 9 cạnh sai nhưng bác nhầm thêm 3 cạnh đúng. Mẫu chỉ gồm cạnh đồng xuất hiện, nên không suy rộng tỷ lệ này cho toàn đồ thị. Chủ dự án quyết định không lọc toàn bộ (trả lời tại mục 34, sự kiện e560).

Nguồn đối chiếu là SEMANTIC_PILOT.md và SEMANTIC_41.md trong relation-audit-48df709. Không chạy lại mô hình. Tái tạo thống kê bằng `python graph_structure.py` từ thư mục ER_92133. Tệp structure.json lưu phân bố từng bậc, số thành phần theo kích thước và danh sách khóa nút cô lập.
""")
    (OUT / "structure.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
