"""Công cụ tái lập cho mục 17: Token-F1 tiếng Việt, đối chứng truy hồi offline, bảng so sánh và chấm mù trộn.

Cách chạy (từ thư mục gốc repo):
    python -m src.evaluation.muc17 token-f1
    python -m src.evaluation.muc17 export-comparison
"""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

from src import config
from src.evaluation.grading import export_blind, read_marks, read_table, _same_text
from src.evaluation.metrics import (
    CITATION_RE,
    evidence_hit,
    source_hit,
    spearman_correlation,
    summarize,
    to_markdown,
    token_f1_scores,
)
from src.evaluation.questions import load_questions
from src.evaluation.runner import KEEP_FIELDS
from src.pipelines.base import NOT_FOUND

DEFAULT_TOKEN_F1_DIR = config.PROJECT_ROOT / "results" / "muc17_token_f1"
DEFAULT_V2M3_MODEL = "BAAI/bge-reranker-v2-m3"

WATCHED_DATA_FILES = (
    ("index", "chunks.jsonl"),
    ("index", "vectors.npy"),
    ("index", "meta.json"),
    ("graph", "graph.json"),
    ("graph", "communities.json"),
    ("graph", "entity_vectors.npz"),
)

METRIC_EXTRACTORS = (
    ("token_f1", lambda x: x["token_f1"]),
    ("answer_recall", lambda x: x["answer_recall"]),
    ("token_precision", lambda x: x["token_precision"]),
    ("faithfulness", lambda x: (x.get("ragas") or {}).get("faithfulness")),
    ("answer_relevancy", lambda x: (x.get("ragas") or {}).get("answer_relevancy")),
    ("context_precision", lambda x: (x.get("ragas") or {}).get("context_precision")),
    ("context_recall", lambda x: (x.get("ragas") or {}).get("context_recall")),
    ("source_hit", lambda x: x.get("source_hit")),
    ("evidence_hit", lambda x: x.get("evidence_hit")),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_data_hashes(data_dir: Path) -> dict[str, str]:
    out = {}
    for parts in WATCHED_DATA_FILES:
        p = data_dir.joinpath(*parts)
        if p.exists():
            out["/".join(parts)] = sha256_file(p)
    return out


def _spearman_bundle(subset: list[dict], check_scipy: bool = True) -> dict[str, dict]:
    sp_fn = None
    if check_scipy:
        try:
            from scipy.stats import spearmanr

            sp_fn = spearmanr
        except ImportError:
            sp_fn = None

    # In case scipy returns NaN for constant arrays, store None
    out = {}
    for name, fn in METRIC_EXTRACTORS:
        pairs = [(x["ai_blind_grade"], fn(x)) for x in subset if x["ai_blind_grade"] is not None and fn(x) is not None]
        if len(pairs) < 2:
            continue
        ys, xs = zip(*pairs)
        rho = spearman_correlation(list(xs), list(ys))
        entry = {"n": len(pairs), "spearman": None if rho is None else round(rho, 4)}
        if sp_fn is not None and rho is not None:
            sp = sp_fn(list(xs), list(ys))
            assert abs(rho - float(sp.statistic)) < 1e-9, f"Spearman lệch scipy ở {name}: {rho} vs {sp.statistic}"
            entry["p_value"] = round(float(sp.pvalue), 6)
        out[name] = entry
    return out


def compute_token_f1_report(answers_path: Path, grades_path: Path, out_dir: Path) -> dict:
    """Tính Token-F1, Precision, Recall đáp án và tương quan Spearman với điểm chấm mù của tác tử AI (chỉ đọc)."""
    answers_path = Path(answers_path)
    grades_path = Path(grades_path)
    out_dir = Path(out_dir)

    ans_sha_before = sha256_file(answers_path)
    grd_sha_before = sha256_file(grades_path)

    rows = [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    from src.evaluation.grading import load_grades

    grades = load_grades(grades_path)
    denoms = _denominators_by_type([r for r in rows if r.get("method") == rows[0].get("method")]) if rows else {}

    per_row_unrounded = []
    per_row_saved = []
    for r in rows:
        ts = token_f1_scores(r.get("answer"), r.get("ground_truth"))
        is_refusal = (r.get("answer") or "").strip() == NOT_FOUND
        ai_grade = grades.get((r["question_id"], r["method"]))
        base = {
            "question_id": r["question_id"],
            "method": r["method"],
            "method_key": r.get("method_key"),
            "type": r["type"],
            "ai_blind_grade": ai_grade,
            "manual_grade": ai_grade,  # giữ khoá cũ tương thích script kiểm tra độc lập
            "is_exact_refusal": is_refusal,
            "source_hit": r.get("source_hit"),
            "evidence_hit": r.get("evidence_hit"),
            "ragas": r.get("ragas"),
        }
        per_row_unrounded.append({
            **base,
            "token_precision": ts["token_precision"] if ts else None,
            "token_recall": ts["token_recall"] if ts else None,
            "token_f1": ts["token_f1"] if ts else None,
            "answer_recall": ts["token_recall"] if ts else None,
        })
        per_row_saved.append({
            **base,
            "token_precision": round(ts["token_precision"], 6) if ts else None,
            "token_recall": round(ts["token_recall"], 6) if ts else None,
            "token_f1": round(ts["token_f1"], 6) if ts else None,
            "answer_recall": round(ts["token_recall"], 6) if ts else None,
        })

    summary = summarize(rows, grades=grades)
    non_refusal_unrounded = [x for x in per_row_unrounded if not x["is_exact_refusal"]]
    non_refusal_saved = [x for x in per_row_saved if not x["is_exact_refusal"]]

    corrs_all_unrounded = _spearman_bundle(per_row_unrounded)
    corrs_no_ref_unrounded = _spearman_bundle(non_refusal_unrounded)
    corrs_all_6dec = _spearman_bundle(per_row_saved)
    corrs_no_ref_6dec = _spearman_bundle(non_refusal_saved)

    method_names = [m for m in config.METHODS.values() if any(x["method"] == m for x in non_refusal_unrounded)]
    nr_stats = {}
    for m in method_names:
        sub = [x for x in non_refusal_unrounded if x["method"] == m and x["token_f1"] is not None]
        if sub:
            nr_stats[m] = {
                "n": len(sub),
                "token_f1": round(sum(x["token_f1"] for x in sub) / len(sub), 3),
                "answer_recall": round(sum(x["answer_recall"] for x in sub) / len(sub), 3),
                "token_precision": round(sum(x["token_precision"] for x in sub) / len(sub), 3),
            }

    ref_counts = {
        m: sum(1 for x in per_row_unrounded if x["method"] == m and x["is_exact_refusal"])
        for m in method_names
    }

    assert sha256_file(answers_path) == ans_sha_before
    assert sha256_file(grades_path) == grd_sha_before

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "per_row_scores.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in per_row_saved) + "\n", encoding="utf-8"
    )
    payload = {
        "source_answers_file": str(answers_path),
        "source_answers_sha256": ans_sha_before,
        "source_grades_file": str(grades_path),
        "source_grades_sha256": grd_sha_before,
        "grading_origin": "AI agent blind grading (cham_ABC.csv / khoa_ABC.csv) — chưa có người chấm thứ hai / chưa đo Cohen's kappa.",
        "total_rows": len(per_row_saved),
        "scored_rows": sum(x["token_f1"] is not None for x in per_row_saved),
        "exact_refusals_total": sum(ref_counts.values()),
        "exact_refusals_by_method": ref_counts,
        "summary": summary,
        "non_refusal_stats": nr_stats,
        "spearman_all_300": corrs_all_unrounded,
        "spearman_no_refusal_253": corrs_no_ref_unrounded,
        "spearman_all_300_from_6dec": corrs_all_6dec,
        "spearman_no_refusal_253_from_6dec": corrs_no_ref_6dec,
    }
    (out_dir / "summary_300.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary_300.md").write_text(
        "> Lưu ý: cột `Chấm tay` trong bảng dưới lấy từ `results/manual_grading.csv`, là **điểm chấm mù của tác tử AI** "
        f"(chưa có người chấm thứ hai hay đo đồng thuận Cohen's kappa). {_format_denom_sentence(denoms)}\n\n"
        + to_markdown(summary) + "\n",
        encoding="utf-8",
    )
    return payload


def _validate_data_dir(data_dir: Path, need_graph: bool = True) -> None:
    index_meta = data_dir / "index" / "meta.json"
    if not index_meta.exists():
        raise FileNotFoundError(
            f"Thiếu vector index tại {index_meta}. Hãy trỏ --data-dir tới bản sao dữ liệu đầy đủ (có index/ và graph/graph.json)."
        )
    if need_graph:
        graph_file = data_dir / "graph" / "graph.json"
        if not graph_file.exists():
            raise FileNotFoundError(
                f"Thiếu đồ thị tri thức tại {graph_file}. Hãy trỏ --data-dir tới bản sao dữ liệu đầy đủ (có graph/graph.json)."
            )


def _avg_nullable(values) -> float | None:
    xs = [v for v in values if v is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def run_retrieval_control(
    data_dir: Path,
    questions_path: Path,
    out_dir: Path,
    methods: tuple[str, ...] = ("naive", "rerank", "graph"),
    reranker_model: str = DEFAULT_V2M3_MODEL,
    batch_size: int = 8,
    limit: int = 0,
    offline: bool = True,
) -> dict:
    """Chạy đối chứng truy hồi offline CÙNG ĐIỀU KIỆN (không gọi LLM, định tuyến từ khoá giống nhau)."""
    data_dir = Path(data_dir).resolve()
    questions_path = Path(questions_path).resolve()
    out_dir = Path(out_dir).resolve()
    need_graph = "graph" in methods
    _validate_data_dir(data_dir, need_graph=need_graph)

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import numpy as np

    from src.graph.communities import load_communities
    from src.graph.memory_store import InMemoryGraphStore
    from src.pipelines.factory import build_pipelines
    from src.retrieval.embeddings import SentenceTransformerEmbeddings
    from src.retrieval.reranker import CrossEncoderReranker
    from src.retrieval.vectorstore import VectorStore

    hashes_before = _snapshot_data_hashes(data_dir)
    orig_savez = np.savez

    def _blocked_savez(*a, **kw):
        raise RuntimeError("READ_ONLY_CACHE: từ chối ghi np.savez vào thư mục dữ liệu!")

    old_read_only = config.READ_ONLY_CACHE
    old_data_dir = config.DATA_DIR
    old_results_dir = config.RESULTS_DIR
    old_rerank_model = config.RERANK_MODEL
    old_rerank_bs = config.RERANK_BATCH_SIZE

    try:
        config.READ_ONLY_CACHE = True
        np.savez = _blocked_savez
        config.set_data_root(data_dir)
        config.RERANK_MODEL = reranker_model
        config.RERANK_BATCH_SIZE = batch_size

        meta_info = json.loads((data_dir / "index" / "meta.json").read_text(encoding="utf-8"))
        embed_model = meta_info["embedding_model"]

        t0 = time.perf_counter()
        embedder = SentenceTransformerEmbeddings(embed_model)
        vectorstore = VectorStore.load(embedder, data_dir / "index")
        print(f"Loaded {embed_model} + index ({len(vectorstore)} chunks) in {time.perf_counter() - t0:.1f}s", flush=True)

        store = None
        communities = None
        if need_graph:
            t1 = time.perf_counter()
            store = InMemoryGraphStore(data_dir / "graph" / "graph.json")
            communities = load_communities(data_dir / "graph" / "communities.json")
            print(f"Loaded graph ({store.stats()}) + {len(communities)} comms in {time.perf_counter() - t1:.1f}s", flush=True)

        reranker = None
        if "rerank" in methods:
            t2 = time.perf_counter()
            reranker = CrossEncoderReranker(model_name=reranker_model, max_length=config.RERANK_MAX_LENGTH,
                                            batch_size=batch_size)
            _ = reranker.score("kiểm tra", ["đoạn văn mẫu"])
            print(f"Loaded reranker {reranker_model} (batch_size={batch_size}) in {time.perf_counter() - t2:.1f}s", flush=True)

        pipelines = build_pipelines(
            list(methods),
            llm=None,
            embedder=embedder,
            vectorstore=vectorstore,
            reranker=reranker,
            store=store,
            communities=communities,
        )
        questions = load_questions(questions_path)
        if limit:
            questions = questions[:limit]

        out_dir.mkdir(parents=True, exist_ok=True)
        answers_file = out_dir / "answers.jsonl"
        rows = []
        t_start = time.perf_counter()
        with answers_file.open("w", encoding="utf-8") as af:
            for idx, q in enumerate(questions, 1):
                for key, pipe in pipelines.items():
                    row = {
                        "question_id": q["id"],
                        "question": q["question"],
                        "type": q["type"],
                        "ground_truth": q["ground_truth"],
                        "method": pipe.method,
                        "method_key": key,
                        "data_mode": "retrieval_only",
                        "embedding_model": embed_model,
                        "llm_used": False,
                    }
                    try:
                        res = pipe.query(q["question"], generate=False)
                        for field in KEEP_FIELDS:
                            if field in res:
                                row[field] = res[field]
                        ctxs = res.get("contexts") or []
                        row["source_hit"] = source_hit(res, q["sources"])
                        row["evidence_hit"] = evidence_hit(res, q["evidence"])
                        row["contexts_count"] = len(ctxs)
                        row["contexts_chars"] = sum(len(c) for c in ctxs)
                        # Không lưu nguyên văn đoạn trích có bản quyền vào file kết quả chia sẻ
                        row["contexts"] = []
                        row["contexts_redacted"] = True
                    except Exception as exc:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    rows.append(row)
                    af.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                af.flush()
                if idx <= 2 or idx % 5 == 0 or idx == len(questions):
                    elapsed = time.perf_counter() - t_start
                    rate = elapsed / idx
                    eta = rate * (len(questions) - idx)
                    print(f"[{idx:3d}/{len(questions)}] {q['id']} xong | elapsed={elapsed:.1f}s | avg={rate:.1f}s/q | ETA={eta/60:.1f}m", flush=True)
    finally:
        np.savez = orig_savez
        config.READ_ONLY_CACHE = old_read_only
        config.set_data_root(old_data_dir, old_results_dir)
        config.RERANK_MODEL = old_rerank_model
        config.RERANK_BATCH_SIZE = old_rerank_bs

    hashes_after = _snapshot_data_hashes(data_dir)
    assert hashes_before == hashes_after, "Dữ liệu gốc/bản sao đã bị thay đổi trong lúc chạy!"

    graph_local_ids = {r["question_id"] for r in rows if r["method_key"] == "graph" and r.get("search_type") == "Local"}

    common_local_ids = sorted(graph_local_ids)
    by_method = {}
    for key in methods:
        m_name = config.METHODS[key]
        m_rows = [r for r in rows if r["method_key"] == key]
        loc_rows = [r for r in m_rows if r["question_id"] in common_local_ids]
        by_method[m_name] = {
            "method_key": key,
            "n_all": len(m_rows),
            "errors": sum(bool(r.get("error")) for r in m_rows),
            "source_hit_all": _avg_nullable(r.get("source_hit") for r in m_rows if not r.get("error")),
            "evidence_hit_all": _avg_nullable(r.get("evidence_hit") for r in m_rows if not r.get("error")),
            "source_hit_common_local": _avg_nullable(r.get("source_hit") for r in loc_rows if not r.get("error")),
            "evidence_hit_common_local": _avg_nullable(r.get("evidence_hit") for r in loc_rows if not r.get("error")),
            "avg_contexts_count": round(sum(r.get("contexts_count", 0) for r in m_rows) / max(len(m_rows), 1), 2),
            "avg_contexts_chars": round(sum(r.get("contexts_chars", 0) for r in m_rows) / max(len(m_rows), 1), 1),
            "avg_latency": round(sum((r.get("latency") or 0.0) for r in m_rows) / max(len(m_rows), 1), 3),
            "max_chunks": max((len(r.get("chunks") or []) for r in m_rows), default=0),
            "max_paths": max((len(r.get("graph_paths") or []) for r in m_rows), default=0),
            "search_type_counts": {
                st: sum(1 for r in m_rows if r.get("search_type") == st)
                for st in sorted({r.get("search_type") or "N/A" for r in m_rows})
            },
        }

    summary = summarize(rows)
    for item in summary:
        if item["type"] == "all":
            item.update(_denominators_by_type([r for r in rows if r["method"] == item["method"]])["all"])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "data_mode": "retrieval_only",
        "data_dir": str(data_dir),
        "questions_file": str(questions_path),
        "questions_sha256": sha256_file(questions_path),
        "embedding_model": embed_model,
        "reranker_model": reranker_model,
        "expected_reranker_model": DEFAULT_V2M3_MODEL,
        "reranker_is_substitute": reranker_model != DEFAULT_V2M3_MODEL,
        "llm_used": False,
        "routing_mode": "heuristic_keyword (không có LLM analyze())",
        "total_questions": len(questions),
        "common_local_count": len(common_local_ids),
        "methods": list(methods),
        "hashes_before": hashes_before,
        "hashes_after": hashes_after,
        "data_sha256_verified_unchanged": hashes_before == hashes_after,
        "by_method": by_method,
        "note": (
            f"ĐỐI CHỨNG TRUY HỒI OFFLINE CÙNG ĐIỀU KIỆN — không gọi LLM, định tuyến từ khoá giống nhau, "
            f"reranker={reranker_model}. Không gán Token-F1/Recall/RAGAS/Chấm điểm AI."
        ),
    }
    payload = {"meta": meta, "summary": summary}
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"> **Lưu ý:** {meta['note']}",
        "",
        f"### Tóm tắt đối chứng cùng điều kiện (100 câu / {len(common_local_ids)} câu Local chung)",
        "",
        "| Pipeline | Nguồn / Bằng chứng (tất cả) | Nguồn / Bằng chứng (Local chung) | Mục / ký tự TB | Tối đa chunk / đường | Latency TB (s) |",
        "|---|---|---|---|---|---|",
    ]
    for m_name, st in by_method.items():
        all_str = f"{st['source_hit_all']:.3f} / {st['evidence_hit_all']:.3f}" if st["source_hit_all"] is not None else "—"
        loc_str = (
            f"{st['source_hit_common_local']:.3f} / {st['evidence_hit_common_local']:.3f}"
            if st["source_hit_common_local"] is not None else "—"
        )
        md_lines.append(
            f"| {m_name} | {all_str} | {loc_str} | {st['avg_contexts_count']} / {st['avg_contexts_chars']} | "
            f"{st['max_chunks']} / {st['max_paths']} | {st['avg_latency']:.3f} |"
        )
    md_lines += ["", "### Chi tiết theo loại câu hỏi", "", to_markdown(summary), ""]
    (out_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return payload


BASELINE_METHODS = ("Naive RAG", "RAG + Re-ranking", "GraphRAG")
DEFAULT_EXPECTED_QUESTIONS = 100
OFFICIAL_GRAPH_SAME_SESSION_DEFAULT = "results/thi_nghiem_graph_rerank/official_graph_shared/answers.jsonl"
# SHA-256 UTF-8 của câu hỏi, đáp án lịch sử và đáp án đã đối chiếu PDF (trang 7).
_CORRECTIONS = {
    "s029": [
        "9cb1ad4cf21ef444b828300fa093ac00df85bb9062a6ebfc7409d7288637ec7d",
        "42a252206ba4b273aa4dccb1981a72a65d2a980754fa54322809d31e3309e0da",
        "f00802391b31b6ae4c73968bcdf560bdc872ce28dc1950b27b184e7fe0d7eab4"
    ],
    "s034": [
        "8672a31295d51ecc92bede297602dffcfde6ae2ed14cda2b0f2b0e298a1eaef0",
        "0cf25c6b345e97723cab905b93b1e5bc49918fe87c626342ed3c2dcfe40ce826",
        "d5c173936a943541df681b9a42619c5b754875d211af7bac6bd65f490abdd4f7"
    ]
}

_OFFICIAL = {
    "llm_provider": "openai", "llm_model": "gpt-4o-mini", "llm_temperature": 0.1,
    "graph_search_mode": "auto", "data_mode": "llm_run", "llm_used": True,
    "analyze_prompt_sha256": "bf8ed80bcc915585", "m17_prompt_sha256": "8aa5d34af85d4318",
    "embedding_backend": "sentence-transformers", "embedding_model": "BAAI/bge-m3",
}


def validate_official_config(row):
    expected = dict(_OFFICIAL)
    for key, value in expected.items():
        if row.get(key) != value or type(row.get(key)) is not type(value):
            raise ValueError(f"Provenance LLM chính thức: cần {key}={value}, nhận {row.get(key)!r}.")
    if not isinstance(row.get("run_id"), str) or not row["run_id"].strip():
        raise ValueError("Thiếu run_id.")


def _check_reference(row, ref, *, historical=False):
    qid = row["question_id"]
    for field in ("question", "type", "ground_truth"):
        if not row.get(field) or row[field] != ref.get(field):
            if field != "ground_truth" or not historical or qid not in _CORRECTIONS:
                raise ValueError(f"{qid}: {field} lệch baseline.")
    if qid in _CORRECTIONS:
        texts = [row["question"], row["ground_truth"], ref["ground_truth"]]
        question, old, new = _CORRECTIONS[qid]
        if [hashlib.sha256(t.encode()).hexdigest() for t in texts] != [question, old if historical else new, new]:
            raise ValueError(f"{qid}: question/ground_truth không khớp bản đã xác minh.")


def _normalize_baseline(rows, candidates):
    """Chỉ cập nhật bản sao trong bộ nhớ dùng cho đợt chấm mới."""
    refs = {r["question_id"]: r for r in candidates}
    for row in rows:
        ref = refs[row["question_id"]]
        _check_reference(row, ref, historical=True)
        row["ground_truth"] = ref["ground_truth"]
        row.pop("token_f1", None)
        row.pop("answer_recall", None)


def _format_denom_sentence(denoms: dict[str, dict[str, int]] | None) -> str:
    if not denoms or "all" not in denoms:
        return "Mẫu số: không đọc được file baseline nên chưa xác định được mẫu số nguồn/bằng chứng."
    a = denoms["all"]
    parts_src = []
    parts_ev = []
    for qt in ("single-hop", "multi-hop", "global"):
        if qt in denoms and denoms[qt]["n"] > 0:
            parts_src.append(f"`{qt}` {denoms[qt]['source_n']}/{denoms[qt]['n']}")
            ev_s = f"**{denoms[qt]['evidence_n']}/{denoms[qt]['n']}**" if qt == "global" else f"{denoms[qt]['evidence_n']}/{denoms[qt]['n']}"
            parts_ev.append(f"`{qt}` {ev_s}")
    return (
        f"Mẫu số: `Đúng nguồn` tính trên **{a['source_n']}/{a['n']}** câu ({', '.join(parts_src)}); "
        f"`Có bằng chứng` tính trên **{a['evidence_n']}/{a['n']}** câu ({', '.join(parts_ev)})."
    )


def _validate_generated_rows(
    rows: list[dict],
    label: str,
    expected_methods: tuple[str, ...] | None = None,
    expected_qids: set[str] | None = None,
) -> dict[str, set[str]]:
    """Kiểm tra chặt các dòng đã sinh câu trả lời: không trùng, không lỗi, không rỗng, đủ phương pháp & câu hỏi."""
    if not rows:
        raise ValueError(f"{label} rỗng.")
    seen: set[tuple[str, str]] = set()
    by_method: dict[str, set[str]] = {}
    errors: list[str] = []
    empties: list[str] = []
    for r in rows:
        qid = str(r.get("question_id") or "").strip()
        method = str(r.get("method") or "").strip()
        if not qid or not method:
            raise ValueError(f"{label} có dòng thiếu question_id hoặc method: {r}")
        key = (qid, method)
        if key in seen:
            raise ValueError(f"{label} trùng cặp (question_id, method): {key}")
        seen.add(key)
        by_method.setdefault(method, set()).add(qid)
        if r.get("error"):
            errors.append(f"{qid}/{method}: {r['error']}")
        if not str(r.get("answer") or "").strip():
            empties.append(f"{qid}/{method}")
    if errors:
        raise ValueError(f"{label} có {len(errors)} dòng lỗi (VD: {', '.join(errors[:5])}).")
    if empties:
        raise ValueError(f"{label} có {len(empties)} dòng chưa sinh / câu trả lời rỗng (VD: {', '.join(empties[:5])}).")
    if expected_methods is not None:
        actual_methods = set(by_method)
        wanted_methods = set(expected_methods)
        if actual_methods != wanted_methods:
            raise ValueError(f"{label} không khớp tập phương pháp: cần {sorted(wanted_methods)}, có {sorted(actual_methods)}.")
    all_qids = set.union(*by_method.values()) if by_method else set()
    target_qids = expected_qids if expected_qids is not None else all_qids
    for method, qids in sorted(by_method.items()):
        if qids != target_qids:
            missing = sorted(target_qids - qids)[:5]
            extra = sorted(qids - target_qids)[:5]
            raise ValueError(f"{label} [{method}] lệch tập question_id (thiếu: {missing}; dư: {extra}).")
    return by_method


def _denominators_by_type(rows: list[dict]) -> dict[str, dict[str, int]]:
    out = {}
    for qtype in ("single-hop", "multi-hop", "global", "all"):
        sub = rows if qtype == "all" else [r for r in rows if r.get("type") == qtype]
        out[qtype] = {
            "n": len(sub),
            "source_n": sum(r.get("source_hit") is not None for r in sub),
            "evidence_n": sum(r.get("evidence_hit") is not None for r in sub),
        }
    return out


# Chỉ bỏ ngoặc tròn chứa toàn mã cụm. Giữ số liệu và diễn giải chuyên môn.
_CLUSTER_CITATION = re.compile(r"[ \t]*\(\s*C\d+(?:\s*[,;]\s*C\d+)*\s*\)", re.IGNORECASE)


def _blind_answer(answer: str) -> str:
    return _CLUSTER_CITATION.sub("", CITATION_RE.sub("", answer)).strip()


def export_three_methods(baseline: Path, graph: Path, out: Path, blind: Path | None = None,
                         ai_grades: Path | None = None):
    """Đối chiếu hai baseline lịch sử với GraphRAG mới, không tái sử dụng điểm cũ."""
    import secrets

    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    questions = load_questions(config.PROJECT_ROOT / "data/eval/questions.json", exact_text=True)
    refs = {q["id"]: q for q in questions}
    if len(refs) != DEFAULT_EXPECTED_QUESTIONS:
        raise ValueError("Cần đủ 100 câu hỏi.")
    old, fresh = read(baseline), read(graph)
    _validate_generated_rows(old, "baseline", BASELINE_METHODS, set(refs))
    _validate_generated_rows(fresh, "GraphRAG", ("GraphRAG",), set(refs))
    _normalize_baseline(old, [dict(q, question_id=q["id"]) for q in questions])
    if len({row.get("run_id") for row in fresh}) != 1:
        raise ValueError("GraphRAG lẫn phiên.")
    for row in fresh:
        validate_official_config(row)
        _check_reference(row, refs[row["question_id"]])
        if row.get("search_type") not in ("Local", "Global"):
            raise ValueError("GraphRAG thiếu tuyến.")
    rows = [r for r in old if r["method"] != "GraphRAG"] + fresh
    for row in rows:
        for key in ("ragas", "token_f1", "answer_recall"):
            row.pop(key, None)
    grades = {}
    grading_note = "Chưa có điểm chấm mới."
    if ai_grades:
        marks, bad = read_marks(ai_grades)
        records = read_table(ai_grades)
        expected = {(r["question_id"], r["method"]): r for r in rows}
        if bad or len(records) != len(rows) or set(marks) != set(expected) or any(
                m["grade"] is None for m in marks.values()):
            raise ValueError("Cần đủ 300 điểm hợp lệ, không trùng hoặc thiếu dòng.")
        for record in records:
            key = record["question_id"], record["method"]
            source = expected[key]
            # Đợt AI đã chấm trước khi bỏ mã cụm trong ngoặc tròn.
            variants = (CITATION_RE.sub("", source["answer"]), _blind_answer(source["answer"]))
            if any(record.get(k) != source[k] for k in ("question", "type", "ground_truth")) or not any(
                    _same_text(record.get("answer"), text) for text in variants):
                raise ValueError(f"Điểm không khớp bản chấm của {key}.")
            grades[key] = marks[key]["grade"]
        grading_note = ("Claude Sonnet 5.6 chấm một lượt theo nhãn A/B/C. Chưa có người chấm thứ hai. "
                        "Câu g011 còn lộ mã đoạn trong tệp chấm, có thể khiến AI nhận ra phương pháp. "
                        "Giữ nguyên điểm g011. Đúng = 1, một phần = 0,5, sai = 0.")
    summary = summarize(rows, grades=grades)
    overall = [r for r in summary if r["type"] == "all"]
    denoms = _denominators_by_type(fresh)

    def table(entries):
        return to_markdown(entries).replace("Chấm tay", "Điểm AI")

    def ranking(entries, metric):
        scores = {}
        for r in entries:
            value = r[metric]
            scores.setdefault(value, []).append(f"{r['method']} {value:.3f}")
        return " > ".join(" = ".join(scores[k]) for k in sorted(scores, reverse=True))

    lines = ["# Mục 17 — So sánh ba phương pháp", "",
             "Naive RAG và RAG + Re-ranking dùng câu trả lời lịch sử. GraphRAG dùng phiên mới. "
             "Cả ba dùng cùng đáp án đã sửa s029, s034. Khác phiên sinh có thể ảnh hưởng kết quả.", "",
             "## Tổng thể", "", table(overall), "", grading_note, "",
             "## Theo loại câu hỏi", "", table([r for r in summary if r["type"] != "all"]), "",
             "Mẫu số nguồn và bằng chứng theo từng nhóm (nguồn / bằng chứng / tổng số câu)", ""]
    for name, counts in denoms.items():
        lines.append(f"- {name} — {counts['source_n']} / {counts['evidence_n']} / {counts['n']}")
    lines += ["", "## Thứ hạng theo điểm hiển thị", ""]
    for kind in ("all", *config.QUESTION_TYPES):
        group = [r for r in summary if r["type"] == kind]
        metrics = [("Token-F1", "token_f1"), ("Recall", "answer_recall")]
        if grades:
            metrics.insert(0, ("Điểm AI", "manual_accuracy"))
        lines.append("**" + ("Tổng thể" if kind == "all" else kind) + "**")
        if grades:
            def leaders(key):
                high = max(r[key] for r in group)
                return ", ".join(r["method"] for r in group if r[key] == high)

            ai, f1 = leaders("manual_accuracy"), leaders("token_f1")
            lines.append(f"{ai} dẫn đầu cả điểm AI và Token-F1." if ai == f1 else
                         f"{ai} dẫn đầu điểm AI, còn {f1} dẫn đầu Token-F1.")
        lines.extend(f"- {label} `{ranking(group, key)}`" for label, key in metrics)
        lines.append("")
    if blind:
        # Cùng văn bản cho CSV và grade-merge, chỉ thay đổi bản sao dành cho chấm mù.
        rows = [dict(r, answer=_blind_answer(r["answer"])) for r in rows]
        blind.mkdir(parents=True, exist_ok=False)
        (blind / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        export_blind(rows, directory=blind, seed=secrets.randbits(64))
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(grading_note=grading_note, graph_run_id=fresh[0]["run_id"], main_comparison=overall, summary=summary, denominators_by_type=denoms)
    (out / "comparison_three.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "comparison_three.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.evaluation.muc17", description="Script tái lập mục 17")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("token-f1", help="Tính Token-F1, Recall đáp án và Spearman cho 300 câu trả lời có sẵn")
    pt.add_argument("--answers", default=str(config.PROJECT_ROOT / "results" / "answers.jsonl"))
    pt.add_argument("--grades", default=str(config.PROJECT_ROOT / "results" / "manual_grading.csv"))
    pt.add_argument("--out", default=str(DEFAULT_TOKEN_F1_DIR))

    pr = sub.add_parser("retrieval-control", help="Đối chứng truy hồi offline cùng điều kiện (không gọi LLM)")
    pr.add_argument("--data-dir", required=True, help="Thư mục dữ liệu đầy đủ (có index/ và graph/graph.json)")
    pr.add_argument("--questions", default=str(config.PROJECT_ROOT / "data" / "eval" / "questions.json"))
    pr.add_argument("--methods", default="naive,rerank,graph")
    pr.add_argument("--reranker-model", default=DEFAULT_V2M3_MODEL)
    pr.add_argument("--batch-size", type=int, default=8)
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--out", required=True)

    pc = sub.add_parser("export-comparison", help="So sánh Naive RAG, GraphRAG và RAG + Re-ranking")
    pc.add_argument("--graph-answers", default=OFFICIAL_GRAPH_SAME_SESSION_DEFAULT)
    pc.add_argument("--ai-grades", type=Path, help="CSV điểm Claude Sonnet 5.6 sau grade-merge")
    pc.add_argument("--blind-out", help="Thư mục mới để chấm mù 300 dòng")
    pc.add_argument("--baseline-answers", default="")
    pc.add_argument("--out", default=str(DEFAULT_TOKEN_F1_DIR))

    return p


def main(argv=None):
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.cmd == "token-f1":
        res = compute_token_f1_report(Path(args.answers), Path(args.grades), Path(args.out))
        print(f"Đã ghi {Path(args.out) / 'summary_300.md'} (n={res['total_rows']}, refusals={res['exact_refusals_total']})")
    elif args.cmd == "retrieval-control":
        methods = tuple(m.strip().lower() for m in args.methods.split(",") if m.strip())
        res = run_retrieval_control(
            Path(args.data_dir),
            Path(args.questions),
            Path(args.out),
            methods=methods,
            reranker_model=args.reranker_model,
            batch_size=args.batch_size,
            limit=args.limit,
        )
        print(f"Đã ghi {Path(args.out) / 'summary.md'} (sha256_unchanged={res['meta']['data_sha256_verified_unchanged']})")
    elif args.cmd == "export-comparison":
        export_three_methods(Path(args.baseline_answers or config.PROJECT_ROOT / "results/answers.jsonl"),
                             Path(args.graph_answers), Path(args.out),
                             Path(args.blind_out) if args.blind_out else None, args.ai_grades)
        print(f"Đã ghi {Path(args.out) / 'comparison_three.md'}")


if __name__ == "__main__":
    main()
