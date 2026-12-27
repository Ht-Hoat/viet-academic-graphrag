"""Dòng lệnh của dự án. Chạy từ thư mục gốc repo:

    python -m src.cli demo --offline          # chạy thử toàn bộ trên kho mẫu, không cần API key / tải model
    python -m src.cli prepare                 # 1. đọc + làm sạch PDF trong data/pdfs → chunk
    python -m src.cli index                   # 2. tạo embedding + vector index
    python -m src.cli build-graph --dry-run   # 3a. ước tính số lượt gọi LLM / token trước khi dựng đồ thị
    python -m src.cli build-graph --limit 20  # 3b. dựng thử 20 đơn vị, kiểm tra chất lượng rồi chạy toàn bộ
    python -m src.cli communities             # 4. chia cụm Leiden + tóm tắt cụm
    python -m src.cli build-graph --extractor rules   # đồ thị đối chứng dựng bằng luật, không gọi LLM
    python -m src.cli kg-export               # văn bản sạch từng tài liệu + khung để nhóm tự chọn đoạn gán nhãn
    python -m src.cli kg-sample               # (cách khác) máy chọn ngẫu nhiên đoạn văn để gán nhãn
    python -m src.cli kg-eval                 # chấm hai đồ thị bằng nhãn người gán (không dùng LLM)
    python -m src.cli ask "câu hỏi" --method all
    python -m src.cli evaluate --ragas        # 5. chạy bộ câu hỏi, chấm điểm, xuất bảng
    python -m src.cli grade-blind             # 6a. file chấm tay, tên phương pháp đổi thành A/B/C
    python -m src.cli grade-blind --grader lan --sample 30   # file trống cho người chấm thứ hai
    python -m src.cli grade-merge             # 6b. ghép điểm A/B/C về results/manual_grading.csv
    python -m src.cli summarize               # 6c. tổng hợp lại sau khi chấm tay
    python -m src.cli ooc-verify              # mục 16: kiểm chứng chỉ đọc bộ câu hỏi ngoài kho với chunks.jsonl
    python -m src.cli ooc-eval --retrieval-only  # mục 16: đánh giá từ chối riêng cho từng pipeline
    python -m src.cli stats

Tuỳ chọn chung (đặt TRƯỚC tên lệnh): --data-dir, --results-dir, --embedding hash, --reranker lexical.
"""
import argparse
import json
import sys
from pathlib import Path

from src import config


def _print_table(title: str, data: dict):
    print(f"\n=== {title} ===")
    for key, value in data.items():
        print(f"  {key}: {value}")


def _need_llm(model: str | None = None):
    from src import llm

    if not llm.is_configured(model):
        sys.exit("Chưa cấu hình LLM: đặt LLM_PROVIDER, LLM_MODEL và API key trong file .env (xem .env.example).")


# ===== Các lệnh =====
def cmd_prepare(args):
    from src.data.chunker import chunk_documents, save_chunks
    from src.data.loader import ISSUE_LABELS, corpus_summary, load_corpus, save_pages

    source_dir = Path(args.input) if args.input else (config.SAMPLE_DIR if args.sample else config.PDF_DIR)
    docs, report = load_corpus(source_dir, keep_bad=args.keep_bad)
    if not report:
        sys.exit(f"Không có tài liệu nào (.pdf/.txt/.md) trong {source_dir}")
    chunks = chunk_documents(docs)
    save_pages(docs)
    save_chunks(chunks)
    summary = corpus_summary(report, chunks)
    config.CORPUS_REPORT.parent.mkdir(parents=True, exist_ok=True)
    config.CORPUS_REPORT.write_text(json.dumps({"summary": summary, "documents": report}, ensure_ascii=False,
                                               indent=2), encoding="utf-8")

    print(f"\n{'Tài liệu':45} {'Trang':>10} {'Ký tự':>9}  Ghi chú")
    for row in report:
        note = "; ".join(ISSUE_LABELS.get(i, i) for i in row["issues"])
        note = ("BỎ QUA — " + note) if not row["used"] else note
        print(f"{row['source'][:45]:45} {row['pages_kept']:>4}/{row['pages_total']:<5} {row['chars']:>9}  {note}")
    _print_table("Kho tài liệu", summary)
    print(f"\nĐã ghi {config.CHUNKS_FILE} và {config.CORPUS_REPORT}")


def cmd_index(args):
    from src.data.chunker import load_chunks
    from src.retrieval.embeddings import embedding_name, get_embeddings
    from src.retrieval.vectorstore import VectorStore

    embedder = get_embeddings()
    store = VectorStore.build(load_chunks(), embedder)
    path = store.save()
    _print_table("Vector index", {"chunks": len(store), "embedding": embedding_name(embedder),
                                  "backend": store.backend, "thư mục": path})


def _build_rule_graph(chunks):
    """Đồ thị đối chứng không dùng LLM: trích xuất bằng luật + chia cụm Leiden với tóm tắt dự phòng."""
    from src.graph.communities import build_communities
    from src.graph.memory_store import InMemoryGraphStore
    from src.graph.rule_extract import build_rule_graph

    store = InMemoryGraphStore(config.RULES_GRAPH_FILE, autoload=False)
    stats = build_rule_graph(chunks, store)
    communities = build_communities(store, llm=None, path=config.RULES_COMMUNITIES_FILE)
    _print_table("Kết quả trích xuất bằng luật", stats)
    _print_table("Đồ thị luật", dict(store.stats(), communities=len(communities)))
    print(f"\nĐã ghi {config.RULES_GRAPH_FILE} và {config.RULES_COMMUNITIES_FILE}")


def cmd_build_graph(args):
    from src.data.chunker import load_chunks
    from src.graph.extract import aggregate, build_knowledge_graph, estimate_extraction, write_graph
    from src.graph.store import get_store

    chunks = load_chunks()
    if getattr(args, "extractor", "llm") == "rules":
        _build_rule_graph(chunks)
        return
    if args.dry_run:
        _print_table("Ước tính trích xuất (chưa gọi LLM)", estimate_extraction(chunks))
        print("\nSo với giới hạn request/ngày và token/ngày của gói API bạn dùng để biết cần chạy mấy ngày.")
        return
    with get_store() as store:
        if args.sample:
            from src.graph.sample import sample_unit_results

            graph = aggregate(sample_unit_results(chunks))
            write_graph(store, graph)
            stats = graph["stats"]
        else:
            _need_llm(config.EXTRACT_MODEL)
            from src.llm import get_llm

            llm = get_llm(config.EXTRACT_MODEL, temperature=0)
            stats = build_knowledge_graph(chunks, store, llm, limit_units=args.limit, reset=not args.no_reset)
        _print_table("Kết quả trích xuất", stats)
        _print_table(f"Đồ thị ({config.GRAPH_BACKEND})", store.stats())


def cmd_communities(args):
    from src import llm as llm_module
    from src.graph.communities import build_communities
    from src.graph.store import get_store

    llm = None
    if not args.no_llm:
        _need_llm()
        llm = llm_module.get_llm(temperature=0)
    with get_store() as store:
        communities = build_communities(store, llm)
    print(f"\nĐã lưu {len(communities)} cụm vào {config.COMMUNITIES_FILE}")
    for c in communities:
        print(f"  C{c['id']} ({c['size']} thực thể, {c['generated_by']}): {c['title']}")


def print_result(result: dict, show_contexts: bool = False):
    header = f"\n##### {result['method']}"
    if result.get("search_type"):
        header += f" [{result['search_type']}]"
    print(header + f" — {result['latency']}s ({', '.join(f'{k} {v}s' for k, v in result['timings'].items())})")
    if result.get("seed_entities"):
        print("Thực thể xuất phát: " + ", ".join(result["seed_entities"]))
    if result.get("graph_paths"):
        print("Đường quan hệ:")
        for fact in result["graph_paths"][:8]:
            print(f"  - {fact}")
    if result.get("initial_ranks"):
        print("Vị trí ban đầu trong vector search của các chunk được chọn: " + ", ".join(map(str, result["initial_ranks"])))
    print("Nguồn: " + "; ".join(result["sources"]))
    if result["answer"]:
        print("\nTrả lời:\n" + result["answer"])
    if show_contexts or not result["answer"]:
        print("\nNgữ cảnh truy hồi:")
        for i, context in enumerate(result["contexts"], 1):
            print(f"  [{i}] {context[:220].strip()}{'...' if len(context) > 220 else ''}")


def cmd_ask(args):
    from src.pipelines.factory import build_pipelines

    generate = not args.retrieval_only
    if generate:
        _need_llm()
    pipelines = build_pipelines(args.method, llm="auto" if generate else None)
    for pipeline in pipelines.values():
        print_result(pipeline.query(args.question, generate=generate), show_contexts=args.contexts)


def _run_ragas(rows: list[dict]):
    _need_llm(config.JUDGE_MODEL)
    from src.evaluation.ragas_eval import score_rows
    from src.llm import get_llm
    from src.pipelines.factory import index_embedder

    print(f"\nChấm RAGAS bằng {config.LLM_PROVIDER}/{config.JUDGE_MODEL}...")
    score_rows(rows, get_llm(config.JUDGE_MODEL, temperature=0), index_embedder())


def cmd_evaluate(args):
    from src.evaluation.questions import describe, load_questions
    from src.evaluation.grading import backup, export_manual_grading
    from src.evaluation.runner import load_rows, run_questions, save_rows, write_summary
    from src.evaluation.metrics import to_markdown
    from src.pipelines.factory import build_pipelines, parse_methods

    selected_methods = parse_methods(args.methods)
    generate = not args.retrieval_only
    if config.RESULTS_DIR.resolve() == config.PROJECT_ROOT / "results" and any(
        (config.RESULTS_DIR / name).exists() for name in ("answers.jsonl", "summary.json", "summary.md")
    ):
        raise SystemExit("Đã có kết quả trong results/. Dùng --results-dir <thư_mục_mới> trước evaluate.")

    questions = load_questions(args.questions)
    if getattr(args, "ids", None):
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        missing = [i for i in wanted if i not in {q["id"] for q in questions}]
        if missing:
            raise SystemExit(f"Không có câu hỏi id: {', '.join(missing)}")
        questions = [q for q in questions if q["id"] in wanted]
    if args.limit:
        questions = questions[:args.limit]
    _print_table("Bộ câu hỏi", describe(questions))
    if not (config.INDEX_DIR / "meta.json").exists():
        raise SystemExit(
            f"Chưa có vector index tại {config.INDEX_DIR}. "
            "Hãy truyền --data-dir tới bản sao dữ liệu đầy đủ (có index/ và graph/graph.json)."
        )
    if "graph" in selected_methods and config.GRAPH_BACKEND == "memory":
        if not config.GRAPH_FILE.exists():
            raise SystemExit(
                f"Chưa có đồ thị tại {config.GRAPH_FILE}. "
                "Hãy truyền --data-dir tới bản sao dữ liệu đầy đủ (có graph/graph.json)."
            )
    import hashlib
    from datetime import datetime
    from src.pipelines.graph_rag import ANALYZE_PROMPT, MAP_PROMPT, REDUCE_PROMPT
    from src.pipelines.base import ANSWER_PROMPT

    index_meta = json.loads((config.INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
    run_meta = {
        "embedding_backend": config.EMBEDDING_BACKEND,
        "embedding_model": index_meta["embedding_model"],
        "run_id": getattr(args, "session_id", None) or datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
        "data_mode": "retrieval_only" if not generate else ("offline_hash" if config.EMBEDDING_BACKEND == "hash" else "llm_run"),
        "llm_used": generate,
        "llm_provider": config.LLM_PROVIDER if generate else None,
        "llm_model": config.LLM_MODEL if generate else None,
        "llm_temperature": config.LLM_TEMPERATURE if generate else None,
        "graph_search_mode": config.GRAPH_SEARCH_MODE,
        "analyze_prompt_sha256": hashlib.sha256(ANALYZE_PROMPT.encode("utf-8")).hexdigest()[:16],
        "m17_prompt_sha256": hashlib.sha256((ANALYZE_PROMPT + MAP_PROMPT + REDUCE_PROMPT + ANSWER_PROMPT).encode("utf-8")).hexdigest()[:16],
    }
    if generate:
        _need_llm()
    if "rerank" in selected_methods or "graph" in selected_methods:
        llm_desc = (f"{config.LLM_PROVIDER}/{config.LLM_MODEL} (temp={config.LLM_TEMPERATURE})"
                    if generate else "none (retrieval-only)")
        print(f"Cấu hình chạy: run_id={run_meta['run_id']} | data_dir={config.DATA_DIR} | llm={llm_desc} | "
              f"graph_mode={config.GRAPH_SEARCH_MODE} | reranker={config.RERANKER_BACKEND} "
              f"({config.RERANK_MODEL}) | read_only_cache={config.READ_ONLY_CACHE}")
    pipelines = build_pipelines(selected_methods, llm="auto" if generate else None)
    rows = run_questions(pipelines, questions, generate=generate, run_meta=run_meta)
    if args.ragas and generate:
        _run_ragas(rows)
    answers_path = config.RESULTS_DIR / "answers.jsonl"
    if answers_path.exists():
        new = {(r["question_id"], r["method"]): r.get("answer") for r in rows}
        lost = sum(1 for r in load_rows() if r.get("answer") and new.get((r["question_id"], r["method"])) != r["answer"])
        if lost:
            print(f"Lưu ý: lần chạy này ghi đè {lost} câu trả lời cũ trong {answers_path.name} — "
                  f"bản cũ đã sao lưu: {backup(answers_path)}")
    save_rows(rows)
    summary = write_summary(rows)
    if generate:
        report = {}
        export_manual_grading(rows, report=report)
        if report["backup"]:
            print(f"Lưu ý: bỏ {report['changed']} điểm chấm tay vì câu trả lời đã đổi và {report['removed']} điểm của "
                  f"lượt không có trong lần chạy này — bản cũ đã sao lưu: {report['backup']}")
    errors = [r for r in rows if r.get("error")]
    print("\n" + to_markdown(summary))
    print(f"\nĐã ghi kết quả vào {config.RESULTS_DIR}" + (f" — {len(errors)} lượt lỗi, xem trường 'error' "
                                                         "trong answers.jsonl" if errors else ""))


def cmd_pool_check(args):
    from src.evaluation.pool_check import check_pools, pool_table
    from src.evaluation.questions import load_questions
    from src.pipelines.factory import build_pipelines

    _need_llm()  # phân tích câu hỏi (1 lượt mỗi câu); không sinh câu trả lời, không chạy reranker
    pipelines = build_pipelines("naive,naive12,rerank30,graph30,graph_loc")
    rows = check_pools(pipelines, load_questions(args.questions))
    out = config.RESULTS_DIR / "ung_vien.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pool_table(rows))
    print(f"\nĐã ghi từng câu vào {out}")


def _print_bad_cells(bad: list):
    if bad:
        shown = ", ".join(f"{name + ' ' if name else ''}dòng {line}: '{value}'" for name, line, value in bad[:10])
        print(f"\nCẢNH BÁO: {len(bad)} ô grade không đọc được nên bị bỏ qua ({shown}{' …' if len(bad) > 10 else ''})."
              " Chỉ ghi: đúng / một phần / sai.")


def cmd_summarize(args):
    from src.evaluation.grading import read_marks
    from src.evaluation.metrics import to_markdown
    from src.evaluation.runner import load_rows, save_rows, write_summary

    rows = load_rows()
    if args.ragas:
        _run_ragas(rows)
        save_rows(rows)
    grades_path = Path(args.grades) if args.grades else config.RESULTS_DIR / "manual_grading.csv"
    marks, bad = read_marks(grades_path) if grades_path.exists() else ({}, [])
    grades = {key: m["grade"] for key, m in marks.items() if m["grade"] is not None}
    summary = write_summary(rows, grades=grades)
    print(to_markdown(summary))
    print(f"\nĐã cập nhật {config.RESULTS_DIR / 'summary.md'} ({len(grades)} lượt đã chấm tay)")
    _print_bad_cells([("", line, value) for line, value in bad])


def cmd_grade_blind(args):
    from src.evaluation.grading import export_blind, export_blind_copy
    from src.evaluation.runner import load_rows

    if args.grader:
        try:
            path, qids = export_blind_copy(load_rows(), args.grader, sample=args.sample, seed=args.seed,
                                           force=args.force)
        except (FileExistsError, FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc))
        print(f"Đã tạo {path}\n  — {len(qids)} câu × 3 câu trả lời, cột grade để trống, cùng khoá A/B/C với file chính.")
        print("Người chấm chỉ mở file này: không mở cham_ABC.csv của người khác, không mở khoa_ABC.csv.\n"
              "Chấm xong: python -m src.cli grade-merge (in độ đồng thuận, ghi thêm vào dong_thuan.csv)")
        return
    if args.sample:
        raise SystemExit("--sample chỉ dùng cùng --grader")
    try:
        blind, key = export_blind(load_rows(), seed=args.seed, force=args.force)
    except FileExistsError as exc:
        raise SystemExit(str(exc))
    print(f"Đã tạo {blind}\n  — file để chấm: mỗi câu hỏi 3 dòng A/B/C, thứ tự xáo riêng từng câu.")
    print(f"Đã tạo {key}\n  — khoá A/B/C → phương pháp. Đừng mở khi đang chấm.")
    print("Chia việc: mỗi người chép file chấm (lúc còn trống) thành cham_ABC_<tên>.csv rồi chấm bản của mình.\n"
          "Chấm xong: python -m src.cli grade-merge")


def cmd_grade_merge(args):
    from src.evaluation.grading import merge_blind
    from src.evaluation.runner import load_rows

    try:
        report = merge_blind(load_rows())
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    print("Đã đọc: " + ", ".join(f"{name} ({n} ô có điểm)" for name, n in report["files"].items()))
    print(f"Đã ghép {report['graded']}/{report['total']} lượt vào {config.RESULTS_DIR / 'manual_grading.csv'}: "
          + (", ".join(f"{m} {n}" for m, n in sorted(report["by_method"].items())) or "chưa có lượt nào"))
    for item in report["agreement"]:
        kappa = "không tính được" if item["kappa"] is None else item["kappa"]
        print(f"Đồng thuận {item['files'][0]} ↔ {item['files'][1]}: {item['n']} lượt chấm chung, "
              f"giống nhau {item['agree']:.0%}, Cohen's kappa {kappa}")
    if report["disagreements"]:
        print(f"{report['disagreements']} lượt chấm lệch nhau → chưa tính điểm, xem {report['disagree_file']}. "
              "Thống nhất xong thì sửa các file cho khớp rồi chạy lại grade-merge.")
    if report["incomplete"]:
        ids = ", ".join(report["incomplete"][:10]) + (" …" if len(report["incomplete"]) > 10 else "")
        print(f"Lưu ý: {len(report['incomplete'])} câu mới chấm chưa đủ A/B/C ({ids}) — so sánh sẽ lệch nếu để vậy.")
    if report["unknown"]:
        print(f"Bỏ qua {len(report['unknown'])} dòng có question_id/label không có trong khoá.")
    if report["stale"]:
        print(f"Bỏ qua {len(report['stale'])} điểm vì câu trả lời trong file chấm khác câu trả lời hiện tại "
              "(đã chạy lại pipeline?) — cần chấm lại các dòng đó.")
    if report["replaced"]:
        print(f"Đã thay {report['replaced']} điểm cũ trong manual_grading.csv bằng điểm từ file A/B/C.")
    _print_bad_cells(report["bad"])
    print("\nTiếp theo: python -m src.cli summarize")


def cmd_kg_sample(args):
    from src.data.chunker import load_chunks
    from src.evaluation.kg_eval import sample_passages, write_annotation_files

    passages = sample_passages(load_chunks(), n=args.n, seed=args.seed)
    try:
        gold_dir = write_annotation_files(passages, force=args.force)
    except FileExistsError as exc:
        sys.exit(str(exc))
    sources = len({p["nguon"] for p in passages})
    print(f"Đã chọn {len(passages)} đoạn từ {sources} tài liệu → {gold_dir}")
    print("Đọc docs/HUONG_DAN_GAN_NHAN.md rồi gán nhãn vào nguoi_1/ và nguoi_2/ (độc lập), sau đó thống nhất vào chung/.")


def cmd_kg_export(args):
    from src.evaluation.kg_eval import MANUAL_PASSAGES_FILE, TEXTS_DIR, export_clean_texts

    if not config.PAGES_FILE.exists():
        sys.exit(f"Chưa có {config.PAGES_FILE} — chạy `python -m src.cli prepare` trước.")
    pages = [json.loads(line) for line in config.PAGES_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        index = export_clean_texts(pages, force=args.force)
    except FileExistsError as exc:
        sys.exit(str(exc))
    print(f"Đã xuất văn bản sạch của {len(index)} tài liệu → {config.KG_GOLD_DIR / TEXTS_DIR}")
    print(f"Khung dán đoạn đã chọn: {config.KG_GOLD_DIR / MANUAL_PASSAGES_FILE}")


def cmd_kg_check(args):
    from src.evaluation.kg_eval import MANUAL_PASSAGES_FILE, check_manual_passages, parse_manual_passages

    template = config.KG_GOLD_DIR / MANUAL_PASSAGES_FILE
    if not template.exists():
        sys.exit(f"Chưa có {template} — chạy `python -m src.cli kg-export` trước.")
    passages = parse_manual_passages(template)
    pages = [json.loads(line) for line in config.PAGES_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = check_manual_passages(passages, pages)
    lengths = [len(p["van_ban"]) for p in passages]
    print(f"{len(passages)} đoạn đã dán" + (f", dài {min(lengths)}–{max(lengths)} ký tự, tổng {sum(lengths)}" if lengths else ""))
    print("\n".join(f"  - {p}" for p in problems) if problems else "Không có lỗi: mọi đoạn đều nằm nguyên văn trong văn bản sạch.")
    if problems:
        sys.exit(1)


def cmd_kg_eval(args):
    from src.evaluation.kg_eval import evaluate_graphs, save_report, to_markdown

    systems = {"LLM (gpt-4o-mini)": (config.GRAPH_FILE, config.COMMUNITIES_FILE),
               "Luật (không LLM)": (config.RULES_GRAPH_FILE, config.RULES_COMMUNITIES_FILE)}
    report = evaluate_graphs(systems, args.gold_dir)
    out_dir = save_report(report, args.out or config.RESULTS_DIR / "kg_eval")
    print(to_markdown(report))
    print(f"Đã ghi {out_dir} (bao_cao.md, ket_qua.json, loi_tung_doan.csv)")


def cmd_ooc_verify(args):
    from src.evaluation.refusal import OUT_OF_CORPUS_QUESTIONS, load_out_of_corpus, verify_against_chunks

    questions = load_out_of_corpus(args.questions or OUT_OF_CORPUS_QUESTIONS)
    chunks_path = Path(args.chunks) if args.chunks else config.CHUNKS_FILE
    report = verify_against_chunks(questions, chunks_path)
    _print_table("Kiểm chứng bộ câu hỏi ngoài kho (chỉ đọc)", {
        "chunks_file": report["chunks_path"],
        "chunks_sha256": report["chunks_sha256"],
        "chunks_count": report["chunks_count"],
        "sources_count": report["sources_count"],
        "verified_absent": f"{report['verified_absent']}/{report['total_questions']}",
        "failed_ids": ", ".join(report["failed_ids"]) if report["failed_ids"] else "không có",
    })
    for item in report["items"]:
        status = "OK" if item["ok"] else "KHỚP!"
        bad = {t: info["count"] for t, info in item["absent_term_hits"].items() if info["count"] > 0}
        extra = f" | trùng: {bad}" if bad else ""
        related = f" | liên quan trong kho: {item['related_term_counts']}" if item["related_term_counts"] else ""
        print(f"  [{status:5}] {item['id']} ({item['category']}){extra}{related}")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nĐã ghi báo cáo kiểm chứng: {out_path}")
    if not report["all_ok"]:
        sys.exit(1)


def cmd_ooc_eval(args):
    from src.evaluation.refusal import (
        InvalidManualGradeError,
        OUT_OF_CORPUS_QUESTIONS,
        load_out_of_corpus,
        load_refusal_manual_records,
        match_manual_grades,
        run_out_of_corpus,
        save_refusal_outputs,
        score_existing_rows,
        to_markdown_refusal,
    )

    questions = load_out_of_corpus(args.questions or OUT_OF_CORPUS_QUESTIONS)
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        missing = [i for i in wanted if i not in {q["id"] for q in questions}]
        if missing:
            raise SystemExit(f"Không có câu hỏi ngoài kho id: {', '.join(missing)}")
        questions = [q for q in questions if q["id"] in wanted]
    if args.limit:
        questions = questions[:args.limit]

    out_dir = Path(args.out) if args.out else config.RESULTS_DIR / "out_of_corpus"
    manual_records = None
    if args.review_grades:
        try:
            manual_records = load_refusal_manual_records(args.review_grades)
        except (FileNotFoundError, InvalidManualGradeError) as exc:
            raise SystemExit(str(exc))

    existing_review = out_dir / "refusal_review.csv"
    if existing_review.exists() and (
        not args.review_grades or existing_review.resolve() != Path(args.review_grades).resolve()
    ):
        try:
            load_refusal_manual_records(existing_review)
        except InvalidManualGradeError as exc:
            raise SystemExit(str(exc))

    if args.score_file:
        score_path = Path(args.score_file)
        if not score_path.exists():
            raise SystemExit(f"Không tìm thấy file điểm: {score_path}")
        raw_rows = [json.loads(line) for line in score_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        try:
            rows = score_existing_rows(raw_rows, questions=questions, data_mode=args.data_mode)
        except ValueError as exc:
            raise SystemExit(str(exc))
        modes = sorted({r.get("data_mode", "unknown") for r in rows})
        effective_mode = modes[0] if len(modes) == 1 else "mixed"
        meta = {
            "data_mode": effective_mode,
            "data_modes": modes,
            "source_file": str(score_path),
            "questions_file": str(args.questions or OUT_OF_CORPUS_QUESTIONS),
            "note": args.note or f"Chấm offline từ file {score_path.name} (không gọi LLM).",
        }
    else:
        generate = not args.retrieval_only
        if not generate and args.data_mode == "real":
            raise SystemExit("Không thể dùng --data-mode real cùng --retrieval-only.")
        if generate:
            _need_llm()
        from src.pipelines.factory import build_pipelines, index_embedder, is_offline

        data_dir_resolved = Path(config.DATA_DIR).resolve()
        demo_roots = {
            (config.PROJECT_ROOT / "data" / "demo").resolve(),
            (config.PROJECT_ROOT / "data" / "sample_corpus").resolve(),
        }
        offline_or_demo = False
        if generate:
            offline_or_demo = data_dir_resolved in demo_roots or is_offline(index_embedder())
            if offline_or_demo and args.data_mode == "real":
                raise SystemExit("Không thể gắn nhãn 'real' khi chạy trên dữ liệu demo hoặc embedding giả lập (hash).")

        pipelines = build_pipelines(args.methods, llm="auto" if generate else None)
        if not generate:
            data_mode = "retrieval_only"
        elif offline_or_demo:
            data_mode = args.data_mode or ("demo" if data_dir_resolved in demo_roots else "offline_mock")
        else:
            data_mode = args.data_mode or "real"
        rows = run_out_of_corpus(pipelines, questions, generate=generate, data_mode=data_mode)
        meta = {
            "data_mode": data_mode,
            "data_dir": str(config.DATA_DIR),
            "embedding_backend": config.EMBEDDING_BACKEND,
            "reranker_backend": config.RERANKER_BACKEND,
            "methods": list(pipelines.keys()),
            "questions_file": str(args.questions or OUT_OF_CORPUS_QUESTIONS),
            "total_questions": len(questions),
            "note": args.note or (
                "Chỉ truy hồi offline (không gọi LLM sinh câu trả lời nên không tính tỉ lệ từ chối đúng)."
                if not generate else "Đánh giá trên bộ câu hỏi ngoài kho riêng, không thay đổi cách chấm 130 câu có đáp án."
            ),
        }

    manual_grades = None
    if manual_records is not None:
        manual_grades, grade_report = match_manual_grades(rows, manual_records)
        skipped = grade_report["skipped"]
        meta["manual_grade_check"] = {"applied": grade_report["applied"], "skipped_count": len(skipped)}
        if skipped:
            sample = "; ".join(f"{s['question_id']}/{s['method']}: {s['reason']}" for s in skipped[:5])
            print(f"\nCẢNH BÁO: bỏ qua {len(skipped)} điểm chấm tay không khớp với dữ liệu hiện tại "
                  f"({sample}{' …' if len(skipped) > 5 else ''}).")

    saved = save_refusal_outputs(rows, out_dir, meta=meta, manual_grades=manual_grades)
    print("\n" + to_markdown_refusal(saved["summary"], meta=meta))
    print(f"\nĐã ghi kết quả ngoài kho vào {out_dir}")


def cmd_stats(args):
    if config.CORPUS_REPORT.exists():
        _print_table("Kho tài liệu", json.loads(config.CORPUS_REPORT.read_text(encoding="utf-8"))["summary"])
    meta = config.INDEX_DIR / "meta.json"
    if meta.exists():
        _print_table("Vector index", json.loads(meta.read_text(encoding="utf-8")))
    from src.graph.store import get_store

    with get_store() as store:
        _print_table(f"Đồ thị ({config.GRAPH_BACKEND})", store.stats())
    from src import llm

    print(f"\nLLM: {llm.describe()}")


def cmd_demo(args):
    """Chạy trọn quy trình trên kho mẫu, ghi hết vào data/demo (không đụng dữ liệu thật)."""
    from src import llm as llm_module

    config.set_data_root(config.PROJECT_ROOT / "data" / "demo")
    if args.offline:
        config.EMBEDDING_BACKEND, config.RERANKER_BACKEND = "hash", "lexical"
    use_llm = llm_module.is_configured() and not args.offline
    print("Chế độ: " + ("chạy thử offline (embedding giả lập, không gọi LLM)" if args.offline else
                        f"embedding {config.EMBEDDING_MODEL}, LLM {llm_module.describe()}"))
    cmd_prepare(argparse.Namespace(input=None, sample=True, keep_bad=False))
    cmd_index(args)
    cmd_build_graph(argparse.Namespace(dry_run=False, sample=True, limit=None, no_reset=False))
    cmd_communities(argparse.Namespace(no_llm=not use_llm))
    cmd_evaluate(argparse.Namespace(questions=config.SAMPLE_QUESTIONS, limit=None, methods="all",
                                    retrieval_only=not use_llm, ragas=False))
    print(f"\nXong. Hỏi thử trên dữ liệu demo:\n  python -m src.cli --data-dir data/demo ask "
          f"\"Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?\"" + ("" if use_llm else " --retrieval-only"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="Hỏi–đáp tài liệu học thuật tiếng Việt: "
                                     "Naive RAG / RAG + Re-ranking / GraphRAG")
    parser.add_argument("--data-dir", help="Thư mục dữ liệu (mặc định data/)")
    parser.add_argument("--results-dir", help="Thư mục kết quả (mặc định results/ cạnh thư mục dữ liệu)")
    parser.add_argument("--embedding", choices=["sentence-transformers", "hash"], help="Ghi đè EMBEDDING_BACKEND")
    parser.add_argument("--reranker", choices=["cross-encoder", "lexical"], help="Ghi đè RERANKER_BACKEND")
    parser.add_argument("--reranker-model", help="Ghi đè RERANK_MODEL (VD: BAAI/bge-reranker-v2-m3)")
    parser.add_argument("--read-only-cache", action="store_true",
                        help="Cấm ghi đè cache entity_vectors.npz (an toàn khi đọc dữ liệu gốc)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Đọc + làm sạch tài liệu → chunk")
    p.add_argument("--input", help="Thư mục tài liệu (mặc định data/pdfs)")
    p.add_argument("--sample", action="store_true", help="Dùng kho mẫu data/sample_corpus")
    p.add_argument("--keep-bad", action="store_true", help="Giữ cả tài liệu bị cảnh báo (scan, lỗi font...)")
    p.set_defaults(func=cmd_prepare)

    sub.add_parser("index", help="Tạo embedding + vector index").set_defaults(func=cmd_index)

    p = sub.add_parser("build-graph", help="Trích xuất thực thể–quan hệ bằng LLM → đồ thị tri thức")
    p.add_argument("--dry-run", action="store_true", help="Chỉ ước tính số lượt gọi / token, không gọi LLM")
    p.add_argument("--limit", type=int, help="Chỉ xử lý N đơn vị trích xuất đầu (chạy thử)")
    p.add_argument("--no-reset", action="store_true", help="Không xoá đồ thị cũ trước khi ghi")
    p.add_argument("--sample", action="store_true", help="Dùng kết quả trích xuất dựng sẵn cho kho mẫu")
    p.add_argument("--extractor", choices=["llm", "rules"], default="llm",
                   help="rules: dựng đồ thị đối chứng bằng luật, không gọi LLM (ghi vào data/graph_rules)")
    p.set_defaults(func=cmd_build_graph)

    p = sub.add_parser("kg-sample", help="Chọn đoạn văn và tạo file để người gán nhãn thực thể–quan hệ")
    p.add_argument("--n", type=int, default=30, help="Số đoạn (mặc định 30)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="Chọn lại đoạn kể cả khi đã có nhãn (xoá nhãn cũ)")
    p.set_defaults(func=cmd_kg_sample)

    p = sub.add_parser("kg-export", help="Xuất văn bản đã làm sạch từng tài liệu + khung để nhóm tự chọn đoạn gán nhãn")
    p.add_argument("--force", action="store_true", help="Tạo lại khung doan_van_tu_chon.md kể cả khi đã dán đoạn")
    p.set_defaults(func=cmd_kg_export)

    sub.add_parser("kg-check", help="Kiểm tra các đoạn đã dán: nguyên văn, đúng trang, đủ độ dài").set_defaults(
        func=cmd_kg_check)

    p = sub.add_parser("kg-eval", help="Chấm đồ thị LLM và đồ thị luật bằng nhãn người gán (không dùng LLM)")
    p.add_argument("--gold-dir", help="Thư mục nhãn (mặc định data/eval/kg_gold)")
    p.add_argument("--out", help="Thư mục kết quả (mặc định results/kg_eval)")
    p.set_defaults(func=cmd_kg_eval)

    p = sub.add_parser("communities", help="Chia cụm Leiden + tóm tắt cụm")
    p.add_argument("--no-llm", action="store_true", help="Tóm tắt dự phòng, không gọi LLM")
    p.set_defaults(func=cmd_communities)

    p = sub.add_parser("ask", help="Hỏi một câu")
    p.add_argument("question")
    p.add_argument("--method", default="all", help="naive | rerank | graph | all | danh sách cách nhau bởi dấu phẩy")
    p.add_argument("--retrieval-only", action="store_true", help="Chỉ truy hồi, không gọi LLM sinh câu trả lời")
    p.add_argument("--contexts", action="store_true", help="In cả ngữ cảnh truy hồi")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("evaluate", help="Chạy bộ câu hỏi qua các pipeline, xuất bảng so sánh")
    p.add_argument("--questions", help="File câu hỏi (mặc định data/eval/questions.json)")
    p.add_argument("--methods", default="all")
    p.add_argument("--limit", type=int, help="Chỉ chạy N câu đầu")
    p.add_argument("--ids", help="Chỉ chạy các câu có id này, cách nhau bởi dấu phẩy (VD g001,g002)")
    p.add_argument("--session-id", help="ID phiên dùng chung khi chạy nhiều phương pháp riêng để so sánh (VD muc17-rerun-01)")
    p.add_argument("--retrieval-only", action="store_true", help="Chỉ đo truy hồi, không gọi LLM")
    p.add_argument("--ragas", action="store_true", help="Chấm thêm bằng RAGAS (tốn lượt gọi LLM)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("pool-check", help="Đo bằng chứng có trong tập ứng viên của các bản thí nghiệm")
    p.add_argument("--questions", help="File câu hỏi (mặc định data/eval/questions.json)")
    p.set_defaults(func=cmd_pool_check)

    p = sub.add_parser("grade-blind", help="Tạo file chấm tay đổi tên phương pháp thành A/B/C")
    p.add_argument("--seed", type=int, default=0, help="Hạt xáo thứ tự A/B/C và chọn mẫu (mặc định 0)")
    p.add_argument("--force", action="store_true", help="Tạo lại dù file chấm đã có (mất điểm chưa ghép)")
    p.add_argument("--grader", help="Tạo file chấm trống cham_ABC_<tên>.csv cho một người chấm nữa (giữ khoá cũ)")
    p.add_argument("--sample", type=int, help="Cùng --grader: chỉ N câu, chia theo tỉ lệ loại câu")
    p.set_defaults(func=cmd_grade_blind)

    sub.add_parser("grade-merge", help="Ghép điểm từ các file cham_*.csv về results/manual_grading.csv"
                   ).set_defaults(func=cmd_grade_merge)

    p = sub.add_parser("summarize", help="Tổng hợp lại kết quả (sau khi chấm tay / chấm RAGAS)")
    p.add_argument("--grades", help="File chấm tay (mặc định results/manual_grading.csv)")
    p.add_argument("--ragas", action="store_true", help="Chấm RAGAS cho answers.jsonl đã có")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("ooc-verify", help="Kiểm chứng chỉ đọc bộ câu hỏi ngoài kho với chunks.jsonl gốc")
    p.add_argument("--questions", help="File câu hỏi ngoài kho (mặc định data/eval/out_of_corpus.json)")
    p.add_argument("--chunks", help="Đường dẫn chunks.jsonl cần kiểm chứng (chỉ đọc)")
    p.add_argument("--out", help="Đường dẫn lưu báo cáo JSON kiểm chứng")
    p.set_defaults(func=cmd_ooc_verify)

    p = sub.add_parser("ooc-eval", help="Đánh giá riêng khả năng từ chối trên bộ câu hỏi ngoài kho (mục 16)")
    p.add_argument("--questions", help="File câu hỏi ngoài kho (mặc định data/eval/out_of_corpus.json)")
    p.add_argument("--methods", default="all")
    p.add_argument("--limit", type=int, help="Chỉ chạy N câu đầu")
    p.add_argument("--ids", help="Chỉ chạy các câu có id này, cách nhau bởi dấu phẩy")
    p.add_argument("--retrieval-only", action="store_true", help="Chỉ truy hồi offline, không gọi LLM")
    p.add_argument("--score-file", help="Chấm lại một file JSONL đã lưu sẵn (không gọi LLM)")
    p.add_argument("--data-mode", choices=["real", "mock", "offline_mock", "demo", "retrieval_only"],
                   help="Gắn nhãn rõ nguồn dữ liệu trong báo cáo")
    p.add_argument("--review-grades", help="File refusal_review.csv đã chấm tay để tổng hợp kèm")
    p.add_argument("--note", help="Ghi chú hiển thị đầu bảng báo cáo")
    p.add_argument("--out", help="Thư mục kết quả riêng (mặc định <results-dir>/out_of_corpus)")
    p.set_defaults(func=cmd_ooc_eval)

    sub.add_parser("stats", help="Thống kê kho tài liệu, index, đồ thị").set_defaults(func=cmd_stats)

    p = sub.add_parser("demo", help="Chạy trọn quy trình trên kho mẫu")
    p.add_argument("--offline", action="store_true", help="Không tải model, không gọi LLM (embedding giả lập)")
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.data_dir:
        config.set_data_root(Path(args.data_dir).resolve(), args.results_dir)
    elif args.results_dir:
        config.RESULTS_DIR = Path(args.results_dir)
    if args.embedding:
        config.EMBEDDING_BACKEND = args.embedding
    if args.reranker:
        config.RERANKER_BACKEND = args.reranker
    if args.reranker_model:
        config.RERANK_MODEL = args.reranker_model
    if args.read_only_cache:
        config.READ_ONLY_CACHE = True
    args.func(args)


if __name__ == "__main__":
    main()
