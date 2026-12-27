"""Giao diện demo: hỏi đáp và so sánh 3 pipeline, xem đồ thị tri thức, xem kết quả đánh giá.

Chạy:  python -m streamlit run app.py
Dùng dữ liệu demo (sau khi chạy `python -m src.cli demo`):  python -m streamlit run app.py -- --data-dir data/demo
Màu và kiểu chữ: .streamlit/config.toml
"""
import argparse
import json
import sys
from pathlib import Path

import streamlit as st

from src import config

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir")
_args, _ = parser.parse_known_args(sys.argv[1:])
if _args.data_dir:
    config.set_data_root(Path(_args.data_dir).resolve())

from src.data.chunker import source_label  # noqa: E402  (import sau khi đặt thư mục dữ liệu)
from src.pipelines.graph_rag import communities_to_subgraph, paths_to_subgraph  # noqa: E402
from src.ui import (GRADE_BADGES, METHOD_COLORS, METRICS, QUESTION_TYPE_LABELS, RAGAS_SHORT, TYPE_COLORS,  # noqa: E402
                    TYPE_LABELS, escape_md, fmt_number, friendly_error, grades_differ, load_answers, load_summary,
                    metric_rows, question_cases, relation_lines, status, subgraph_to_dot, timing_text, trim_subgraph)

st.set_page_config(page_title="Hỏi đáp tài liệu học thuật tiếng Việt", page_icon="📚", layout="wide")

EXAMPLES = {  # câu hỏi mẫu → loại câu hỏi
    "PhoBERT được tiền huấn luyện trên dữ liệu gì?": "một bước",
    "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?": "nhiều bước",
    "Công cụ tách từ mà PhoBERT sử dụng thuộc bộ công cụ nào?": "nhiều bước",
    "Tổng quan các chủ đề chính trong kho tài liệu là gì?": "tổng quan",
}
METHOD_NOTES = {
    "naive": f"Tìm {config.TOP_K_NAIVE} đoạn văn gần nghĩa nhất với câu hỏi (mô hình nhúng bge-m3), đưa cho LLM viết câu trả lời.",
    "rerank": "Lấy 50 đoạn gần nhất, dùng bge-reranker chấm lại từng đoạn và giữ 5 đoạn tốt nhất. "
              "Chính xác hơn nhưng chậm (khoảng 40–60 giây trên CPU).",
    "graph": "Tìm thực thể trong câu hỏi, đi theo các quan hệ trên đồ thị tri thức, lấy thêm đoạn văn liên quan "
             "(Local). Câu hỏi tổng quan thì đọc tóm tắt các cụm chủ đề (Global).",
}


# ===== Nạp dữ liệu (chỉ nạp một lần) =====
@st.cache_resource(show_spinner="Đang nạp mô hình, vector index và đồ thị — lần đầu mất khoảng 1–2 phút...")
def get_pipelines(with_llm: bool, naive_top_k: int):
    from src.pipelines.factory import build_pipelines

    return build_pipelines("all", llm="auto" if with_llm else None)


@st.cache_resource(show_spinner="Đang nạp đồ thị tri thức...")
def get_graph_store():
    from src.graph.store import get_store

    return get_store()


@st.cache_data
def get_communities():
    from src.graph.communities import load_communities

    return load_communities()


@st.cache_data(show_spinner=False)
def get_overview() -> dict:
    overview = {}
    if config.CORPUS_REPORT.exists():
        report = json.loads(config.CORPUS_REPORT.read_text(encoding="utf-8")).get("summary", {})
        overview.update(documents=report.get("documents_used"), chunks=report.get("chunks"))
    try:
        overview.update(get_graph_store().stats())
    except Exception:  # noqa: BLE001  (chưa dựng đồ thị / Neo4j chưa chạy → bỏ phần số liệu đồ thị)
        pass
    return overview


@st.cache_data(show_spinner="Đang đọc kết quả đánh giá...")
def get_cases() -> list[dict]:
    from src.evaluation.grading import load_grades

    path = config.RESULTS_DIR / "manual_grading.csv"
    return question_cases(load_answers(), load_grades(path) if path.exists() else {})


@st.cache_resource(show_spinner="Đang kiểm tra thư viện mô hình...")
def model_library_error() -> str | None:
    """Thử nạp PyTorch một lần. Windows có thể chặn thư viện này (Application Control): báo trước cho người dùng
    thay vì để họ chờ nạp mô hình rồi mới gặp lỗi. Index dựng bằng embedding giả lập (dữ liệu demo) thì không cần."""
    meta = config.INDEX_DIR / "meta.json"
    if not meta.exists() or json.loads(meta.read_text(encoding="utf-8")).get("embedding_model", "").startswith("hash-"):
        return None
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return friendly_error(exc)
    return None


def set_question(text: str):
    st.session_state.question = text


def type_legend():
    chips = " ".join(f"<span style='background:{color};padding:2px 8px;border-radius:10px;color:#15233F;"
                     f"font-size:0.85rem;white-space:nowrap'>{TYPE_LABELS[etype]}</span>"
                     for etype, color in TYPE_COLORS.items())
    st.markdown(chips, unsafe_allow_html=True)


# ===== Một khung kết quả =====
def show_result(result: dict):
    with st.container(border=True):
        st.markdown(f"##### {result['method']}")
        if result.get("error"):
            st.error(result["error"])
            return
        with st.container(horizontal=True, gap="small"):
            st.badge(f"{result['latency']:.1f} giây", icon=":material/timer:", color="gray")
            if result.get("search_type"):
                st.badge(f"Tìm kiếm {result['search_type']}", icon=":material/hub:", color="violet")
            st.badge(f"{len(result['sources'])} nguồn", icon=":material/description:", color="blue")
        if result["answer"]:
            st.markdown(result["answer"])
        else:
            st.info("Chế độ chỉ truy hồi: chưa sinh câu trả lời. Xem các đoạn văn tìm được ở bên dưới.")
        st.caption("Thời gian: " + timing_text(result["timings"]))

        with st.expander(f"Nguồn ({len(result['sources'])})", icon=":material/description:"):
            st.markdown("\n".join(f"- {escape_md(source)}" for source in result["sources"]))
        if result.get("graph_paths"):
            with st.expander(f"Quan hệ lấy từ đồ thị ({len(result['graph_paths'])})", icon=":material/share:"):
                if result.get("seed_entities"):
                    st.markdown("**Thực thể tìm thấy trong câu hỏi:** " + ", ".join(result["seed_entities"]))
                st.markdown("\n".join(f"- {escape_md(fact)}" for fact in result["graph_paths"]))
        if result.get("subgraph", {}).get("nodes"):
            with st.expander("Hình đồ thị con", icon=":material/hub:"):
                st.graphviz_chart(subgraph_to_dot(result["subgraph"], max_nodes=40), width="stretch")
        chunks = result.get("chunks") or []
        if chunks:
            ranks = result.get("initial_ranks") or []
            with st.expander(f"Đoạn văn đưa cho mô hình ({len(chunks)})", icon=":material/article:"):
                if ranks:
                    st.caption("Vị trí của các đoạn này trong 50 kết quả tìm kiếm ban đầu: "
                               + ", ".join(map(str, ranks)))
                texts = result["contexts"][-len(chunks):]
                for i, (chunk, text) in enumerate(zip(chunks, texts), 1):
                    st.markdown(f"**[{i}] {escape_md(source_label(chunk['source'], chunk['page']))}**")
                    st.caption(escape_md(text))
        elif result.get("communities"):
            with st.expander(f"Cụm chủ đề đã đọc ({len(result['communities'])})", icon=":material/workspaces:"):
                st.markdown("\n".join(f"- C{c['id']}: {escape_md(c['title'])}" for c in result["communities"]))


# ===== Tab 1: hỏi đáp =====
def ask_tab(state: dict):
    if not state["index"]:
        st.error("Chưa có vector index. Chạy `python -m src.cli prepare` rồi `python -m src.cli index` "
                 "(hoặc `python -m src.cli demo --offline` rồi mở "
                 "`python -m streamlit run app.py -- --data-dir data/demo`).")
        return
    if model_library_error():
        st.warning(model_library_error())

    st.text_area("Câu hỏi", key="question", height=90,
                 placeholder="Nhập câu hỏi về nội dung các bài báo, hoặc bấm một câu hỏi mẫu bên dưới.")
    st.caption("Câu hỏi mẫu:")
    with st.container(horizontal=True, gap="small"):
        for i, (text, kind) in enumerate(EXAMPLES.items()):
            st.button(text, key=f"example_{i}", on_click=set_question, args=(text,), help=f"Câu hỏi {kind}")

    left, middle, right = st.columns([3, 2, 1], vertical_alignment="bottom")
    with left:
        methods = st.pills("Phương pháp so sánh", list(config.DEFAULT_METHODS), selection_mode="multi",
                           default=list(config.DEFAULT_METHODS), format_func=config.METHODS.get, key="methods")
    with middle:
        retrieval_only = st.toggle("Chỉ truy hồi (không gọi LLM)", value=not state["llm"], disabled=not state["llm"],
                                   help="Chỉ tìm đoạn văn, không viết câu trả lời: nhanh hơn, không tốn lượt gọi API.")
    with right:
        question = st.session_state.get("question", "").strip()
        ask = st.button("Hỏi", type="primary", icon=":material/send:", width="stretch",
                        disabled=not question or not methods)

    with st.expander("Ba phương pháp khác nhau thế nào?", icon=":material/help:"):
        for column, (key, note) in zip(st.columns(3), METHOD_NOTES.items()):
            column.markdown(f"**{config.METHODS[key]}**  \n{note}")

    if ask:
        chosen = [key for key in config.DEFAULT_METHODS if key in methods]
        results = {}
        with st.status("Đang chuẩn bị...") as box:
            try:
                pipelines = get_pipelines(state["llm"], config.TOP_K_NAIVE)
            except Exception as exc:  # noqa: BLE001
                pipelines, setup_error = {}, friendly_error(exc)
            for key in chosen:
                name = config.METHODS[key]
                box.update(label=f"Đang chạy {name}...")
                try:
                    if not pipelines:
                        raise RuntimeError(setup_error)
                    results[key] = pipelines[key].query(question, generate=not retrieval_only)
                except Exception as exc:  # noqa: BLE001  (lỗi một phương pháp không làm hỏng cả trang)
                    results[key] = {"method": name, "error": friendly_error(exc)}
            failed = sum("error" in result for result in results.values())
            box.update(label=f"Có lỗi ở {failed}/{len(results)} phương pháp" if failed else "Đã trả lời xong",
                       state="error" if failed else "complete")
        st.session_state.last = {"naive_top_k": config.TOP_K_NAIVE, "question": question, "results": results}

    last = st.session_state.get("last")
    if last and last.get("naive_top_k") == config.TOP_K_NAIVE:
        st.markdown(f"#### Kết quả: {escape_md(last['question'])}")
        results = list(last["results"].values())
        errors = {result.get("error") for result in results}
        if len(results) > 1 and None not in errors and len(errors) == 1:
            st.error(errors.pop())  # cùng một lỗi ở mọi phương pháp → báo một lần cho gọn
            return
        for column, result in zip(st.columns(len(results)), results):
            with column:
                show_result(result)


# ===== Tab 2: đồ thị tri thức =====
def entity_view(store):
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    text = left.text_input("Tìm thực thể theo tên", value="PhoBERT", key="entity_query",
                           placeholder="VD: PhoBERT, VnCoreNLP, UIT-VSFC")
    hops = right.segmented_control("Số bước quan hệ", [1, 2], default=1, required=True,
                                   format_func=lambda h: f"{h} bước", key="hops")
    matches = store.search_entities(text, limit=10) if text.strip() else []
    if not matches:
        st.info("Không tìm thấy thực thể nào có tên như vậy.")
        return
    names = {m["key"]: f"{m['name']} ({TYPE_LABELS.get(m['type'], m['type'])})" for m in matches}
    key = st.selectbox("Thực thể khớp với tên đã nhập", list(names), format_func=names.get, key="entity_key")

    paths = store.expand_paths([key], hops=hops, max_degree=config.MAX_NODE_DEGREE, limit=25)
    info = (store.entities_by_keys([key]) or [{"name": key, "type": None, "degree": 0}])[0]
    graph_col, info_col = st.columns([3, 2])
    with graph_col:
        if paths:
            st.graphviz_chart(subgraph_to_dot(paths_to_subgraph(paths, {key}), max_nodes=40, layout="twopi"),
                              width="stretch")
        else:
            st.info("Thực thể này chưa có quan hệ nào trong đồ thị.")
    with info_col:
        with st.container(border=True):
            st.markdown(f"#### {info['name']}")
            st.badge(TYPE_LABELS.get(info["type"], info["type"] or "?"), color="blue")
            documents = sorted({chunk["source"] for chunk in store.chunks_for_entities([key], limit=50)})
            st.markdown(f"**{info.get('degree', 0)}** quan hệ, xuất hiện trong **{len(documents)}** tài liệu")
            if documents:
                st.caption(", ".join(documents))
            lines = relation_lines(paths)
            if lines:
                with st.expander(f"Danh sách quan hệ trên hình ({len(lines)})", expanded=len(lines) <= 12):
                    st.markdown("\n".join(f"- {escape_md(line)}" for line in lines))


def community_view():
    communities = get_communities()
    if not communities:
        st.info("Chưa có tóm tắt cụm — chạy `python -m src.cli build-graph` rồi `python -m src.cli communities`.")
        return
    by_id = {c["id"]: c for c in communities}
    ordered = sorted(communities, key=lambda c: (-c["size"], c["id"]))
    cid = st.selectbox(f"Chọn cụm chủ đề ({len(communities)} cụm, xếp theo số thực thể)", [c["id"] for c in ordered],
                       format_func=lambda i: f"C{i} · {by_id[i]['title']} ({by_id[i]['size']} thực thể)",
                       key="community")
    community = by_id[cid]
    graph_col, info_col = st.columns([3, 2])
    with graph_col:
        drawn = trim_subgraph(communities_to_subgraph([community]), max_nodes=35)
        if drawn["nodes"]:
            st.graphviz_chart(subgraph_to_dot(drawn, max_nodes=35, layout="neato"), width="stretch")
            st.caption(f"Hình vẽ {len(drawn['nodes'])}/{community['size']} thực thể của cụm: những thực thể quan "
                       "trọng nhất có quan hệ với nhau.")
        else:
            st.info("Cụm này không có quan hệ nào giữa các thực thể để vẽ.")
    with info_col:
        with st.container(border=True):
            st.markdown(f"#### C{cid} · {escape_md(community['title'])}")
            st.markdown(community["summary"])
            if community.get("sources"):
                with st.expander(f"Nguồn ({len(community['sources'])})"):
                    st.markdown("\n".join(f"- {escape_md(s)}" for s in community["sources"]))


def graph_tab(state: dict):
    if not state["graph"]:
        st.info("Chưa có đồ thị — chạy `python -m src.cli build-graph`.")
        return
    st.caption("Đồ thị được trích tự động từ các tài liệu: mỗi ô là một thực thể (mô hình, bộ dữ liệu, tác giả…), "
               "mỗi mũi tên là một quan hệ giữa hai thực thể. GraphRAG đi theo các mũi tên này để trả lời "
               "câu hỏi nhiều bước. Màu ô cho biết loại thực thể:")
    type_legend()
    view = st.segmented_control("Xem theo", ["Thực thể", "Cụm chủ đề"], default="Thực thể", required=True,
                                key="graph_view")
    if view == "Thực thể":
        entity_view(get_graph_store())
    else:
        community_view()


# ===== Tab 3: kết quả đánh giá =====
def show_case(case: dict, methods: list[str]):
    st.markdown(f"**Câu hỏi ({QUESTION_TYPE_LABELS.get(case['type'], case['type'])}):** {escape_md(case['question'])}")
    st.markdown(f"**Đáp án chuẩn:** {escape_md(case['ground_truth'])}")
    for column, method in zip(st.columns(len(methods)), methods):
        answer = case["answers"].get(method)
        with column, st.container(border=True):
            st.markdown(f"##### {method}")
            if answer is None:
                st.caption("Không có câu trả lời.")
                continue
            label, color = GRADE_BADGES.get(answer["grade"], ("Chưa chấm", "gray"))
            with st.container(horizontal=True, gap="small"):
                st.badge(f"Chấm tay: {label}", color=color)
                if answer["search_type"]:
                    st.badge(f"Tìm kiếm {answer['search_type']}", color="violet")
            st.markdown(escape_md(answer["answer"]))
            if answer["ragas"]:
                st.caption("RAGAS: " + " · ".join(f"{RAGAS_SHORT.get(k, k)} {v:.2f}" for k, v in answer["ragas"].items()
                                                  if isinstance(v, (int, float))))
            with st.expander(f"Nguồn ({len(answer['sources'])})"):
                st.markdown("\n".join(f"- {escape_md(s)}" for s in answer["sources"]))


def eval_tab():
    summary = load_summary()
    if not summary:
        st.info("Chưa có kết quả — chạy `python -m src.cli evaluate`.")
        return
    import pandas as pd

    overall = [row for row in summary if row["type"] == "all"]
    methods = [row["method"] for row in overall]
    n = overall[0].get("n", 0) if overall else 0
    st.caption(f"Kết quả chạy sẵn trên {n} câu hỏi × {len(methods)} phương pháp. Chấm tay: người chấm không biết "
               "câu trả lời của phương pháp nào (đúng 1, một phần 0,5, sai 0). RAGAS: điểm do LLM chấm.")

    if all(row.get("manual_accuracy") is not None for row in overall):
        base = overall[0]
        for column, row in zip(st.columns(len(overall)), overall):
            diff = row["manual_accuracy"] - base["manual_accuracy"]
            column.metric(f"{row['method']} — điểm chấm tay", f"{row['manual_accuracy']:.3f}", border=True,
                          delta=None if row is base else f"{diff:+.3f} so với {base['method']}")

    qtype = st.segmented_control("Loại câu hỏi", list(QUESTION_TYPE_LABELS), default="all", required=True,
                                 format_func=QUESTION_TYPE_LABELS.get, key="eval_type")
    table = pd.DataFrame(metric_rows(summary, qtype)).set_index("Chỉ số")
    lower_better = {label for label, _, higher in METRICS.values() if not higher}

    def best(row):
        target = row.min() if row.name in lower_better else row.max()
        return ["font-weight:700;color:#1E6B3A" if value == target else "" for value in row]

    st.dataframe(table.style.format("{:.3f}", na_rep="–").apply(best, axis=1), width="stretch")
    st.caption("Chữ xanh đậm: phương pháp tốt nhất ở chỉ số đó (thời gian: thấp nhất).")
    with st.expander("Ý nghĩa các chỉ số", icon=":material/help:"):
        st.markdown("\n".join(f"- **{label}**: {note}" for label, note, _ in METRICS.values()))

    st.markdown("#### Biểu đồ theo loại câu hỏi")
    keys = [key for key in METRICS if any(row.get(key) is not None for row in summary)]
    metric = st.selectbox("Chỉ số", keys, format_func=lambda k: METRICS[k][0], key="chart_metric")
    import altair as alt

    frame = pd.DataFrame(summary)
    data = frame[(frame["type"] != "all") & frame[metric].notna()][["type", "method", metric]].copy()
    data["Loại câu hỏi"] = data["type"].map(QUESTION_TYPE_LABELS)
    data = data.rename(columns={"method": "Phương pháp", metric: "Giá trị"})
    order = [QUESTION_TYPE_LABELS[t] for t in config.QUESTION_TYPES]
    colors = alt.Scale(domain=methods, range=METHOD_COLORS[:len(methods)])
    chart = alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Loại câu hỏi:N", sort=order, axis=alt.Axis(labelAngle=0, title=None)),
        xOffset=alt.XOffset("Phương pháp:N", sort=methods),
        y=alt.Y("Giá trị:Q", title=METRICS[metric][0]),
        color=alt.Color("Phương pháp:N", sort=methods, scale=colors, legend=alt.Legend(title=None, orient="top")),
        tooltip=["Loại câu hỏi", "Phương pháp", alt.Tooltip("Giá trị:Q", format=".3f")],
    ).properties(height=320)
    st.altair_chart(chart, width="stretch")

    st.markdown("#### Xem từng câu hỏi")
    cases = get_cases()
    if not cases:
        st.info("Chưa có file answers.jsonl.")
        return
    only_diff = st.toggle("Chỉ hiện câu mà các phương pháp được chấm khác nhau", key="only_diff")
    shown = [c for c in cases if (qtype == "all" or c["type"] == qtype) and (not only_diff or grades_differ(c))]
    if not shown:
        st.info("Không có câu hỏi nào khớp bộ lọc.")
        return
    by_id = {c["id"]: c for c in shown}
    qid = st.selectbox(f"Câu hỏi ({len(shown)} câu, lọc theo loại câu hỏi ở trên)", list(by_id),
                       format_func=lambda i: f"{i} · {by_id[i]['question']}", key="case")
    show_case(by_id[qid], methods)


# ===== Tab 4: hướng dẫn =====
def guide_tab(state: dict):
    st.markdown(f"""
#### Trang này dùng để làm gì
Trả lời câu hỏi về nội dung các bài báo NLP tiếng Việt và so sánh **ba phương pháp** cạnh nhau trên cùng một
câu hỏi. Cả ba dùng chung một kho đoạn văn và cùng một LLM ({state['llm_name']}); chỉ khác cách tìm ngữ cảnh.

#### Các tab
1. **Hỏi đáp**: gõ câu hỏi hoặc bấm câu hỏi mẫu, chọn phương pháp, bấm **Hỏi**. Mỗi phương pháp hiện một khung kết quả.
   Lần hỏi đầu tiên phải nạp mô hình nên chờ 1–2 phút; RAG + Re-ranking chạy khoảng 40–60 giây mỗi câu trên CPU.
2. **Đồ thị tri thức**: gõ tên một thực thể (VD PhoBERT) để xem các quan hệ quanh nó, hoặc chọn một cụm chủ đề để
   đọc tóm tắt. Đây là dữ liệu GraphRAG dùng khi trả lời.
3. **Kết quả đánh giá**: số liệu của lần chạy đánh giá đầy đủ (không cần gọi API), và xem lại từng câu hỏi cùng
   câu trả lời, điểm chấm tay của cả ba phương pháp.

#### Đọc một khung kết quả
- **Thời gian**: tổng thời gian trả lời; dòng nhỏ bên dưới chia ra từng bước.
- **Tìm kiếm Local / Global** (chỉ GraphRAG): Local đi theo quan hệ quanh các thực thể trong câu hỏi; Global đọc
  tóm tắt các cụm chủ đề, dùng cho câu hỏi tổng quan.
- **Nguồn**: tên file PDF và số trang của các đoạn văn đã dùng.
- **Quan hệ lấy từ đồ thị** và **Hình đồ thị con** (chỉ GraphRAG): những quan hệ được đưa vào ngữ cảnh.
- **Đoạn văn đưa cho mô hình**: đúng những gì LLM được đọc trước khi trả lời. Câu trả lời sai mà đoạn văn đúng
  nghĩa là lỗi ở bước sinh; đoạn văn sai nghĩa là lỗi ở bước tìm kiếm.
- **Chỉ truy hồi**: bật lên để chỉ xem đoạn văn tìm được, không viết câu trả lời, không tốn lượt gọi API.
""")
    st.markdown("#### Trạng thái hệ thống")
    items = (("chunks", "Đoạn văn đã cắt"), ("index", "Vector index"), ("graph", "Đồ thị tri thức"),
             ("communities", "Tóm tắt cụm chủ đề"))
    lines = [f"- {':material/check_circle:' if state[key] else ':material/cancel:'} {label}" for key, label in items]
    llm_icon = ":material/check_circle:" if state["llm"] else ":material/warning:"
    lines.append(f"- {llm_icon} LLM: {state['llm_name']}")
    if state["index"]:
        blocked = model_library_error()
        lines.append(f"- {':material/cancel:' if blocked else ':material/check_circle:'} Thư viện mô hình (PyTorch)"
                     + (": bị Windows chặn" if blocked else ""))
    st.markdown("\n".join(lines))
    st.caption(f"Thư mục dữ liệu: {config.DATA_DIR}")


# ===== Trang chính =====
state = status()
st.title("Hỏi đáp tài liệu học thuật tiếng Việt")
st.caption("So sánh **Naive RAG**, **RAG + Re-ranking** và **GraphRAG** trên kho bài báo xử lý ngôn ngữ tự nhiên "
           "tiếng Việt. Chưa quen? Xem tab **Hướng dẫn**.")
overview = get_overview()
stats = [("Tài liệu", overview.get("documents")), ("Đoạn văn", overview.get("chunks")),
         ("Thực thể", overview.get("entities")), ("Quan hệ", overview.get("relations")),
         ("Cụm chủ đề", overview.get("communities"))]
stats = [(label, value) for label, value in stats if value]
if stats:
    for column, (label, value) in zip(st.columns(len(stats)), stats):
        column.metric(label, fmt_number(value), border=True)

tab_ask, tab_graph, tab_eval, tab_guide = st.tabs([":material/forum: Hỏi đáp", ":material/hub: Đồ thị tri thức",
                                                   ":material/bar_chart: Kết quả đánh giá",
                                                   ":material/help: Hướng dẫn"])
with tab_ask:
    ask_tab(state)
with tab_graph:
    graph_tab(state)
with tab_eval:
    eval_tab()
with tab_guide:
    guide_tab(state)
