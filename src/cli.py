"""Dòng lệnh của dự án. Chạy từ thư mục gốc repo:

    python -m src.cli demo --offline          # chạy thử toàn bộ trên kho mẫu, không cần API key / tải model
    python -m src.cli prepare                 # 1. đọc + làm sạch PDF trong data/pdfs → chunk
    python -m src.cli index                   # 2. tạo embedding + vector index
    python -m src.cli build-graph --dry-run   # 3a. ước tính số lượt gọi LLM / token trước khi dựng đồ thị
    python -m src.cli build-graph --limit 20  # 3b. dựng thử 20 đơn vị, kiểm tra chất lượng rồi chạy toàn bộ
    python -m src.cli communities             # 4. chia cụm Leiden + tóm tắt cụm
    python -m src.cli ask "câu hỏi" --method all
    python -m src.cli evaluate --ragas        # 5. chạy bộ câu hỏi, chấm điểm, xuất bảng
    python -m src.cli summarize               # 6. tổng hợp lại sau khi chấm tay results/manual_grading.csv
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


def cmd_build_graph(args):
    from src.data.chunker import load_chunks
    from src.graph.extract import aggregate, build_knowledge_graph, estimate_extraction, write_graph
    from src.graph.store import get_store

    chunks = load_chunks()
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
    from src.evaluation.runner import export_manual_grading, run_questions, save_rows, write_summary
    from src.evaluation.metrics import to_markdown
    from src.pipelines.factory import build_pipelines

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
    generate = not args.retrieval_only
    if generate:
        _need_llm()
    pipelines = build_pipelines(args.methods, llm="auto" if generate else None)
    rows = run_questions(pipelines, questions, generate=generate)
    if args.ragas and generate:
        _run_ragas(rows)
    save_rows(rows)
    summary = write_summary(rows)
    if generate:
        export_manual_grading(rows)
    errors = [r for r in rows if r.get("error")]
    print("\n" + to_markdown(summary))
    print(f"\nĐã ghi kết quả vào {config.RESULTS_DIR}" + (f" — {len(errors)} lượt lỗi, xem trường 'error' "
                                                         "trong answers.jsonl" if errors else ""))


def cmd_summarize(args):
    from src.evaluation.metrics import to_markdown
    from src.evaluation.runner import load_grades, load_rows, save_rows, write_summary

    rows = load_rows()
    if args.ragas:
        _run_ragas(rows)
        save_rows(rows)
    grades_path = Path(args.grades) if args.grades else config.RESULTS_DIR / "manual_grading.csv"
    grades = load_grades(grades_path) if grades_path.exists() else {}
    summary = write_summary(rows, grades=grades)
    print(to_markdown(summary))
    print(f"\nĐã cập nhật {config.RESULTS_DIR / 'summary.md'} ({len(grades)} lượt đã chấm tay)")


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
    p.set_defaults(func=cmd_build_graph)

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
    p.add_argument("--retrieval-only", action="store_true", help="Chỉ đo truy hồi, không gọi LLM")
    p.add_argument("--ragas", action="store_true", help="Chấm thêm bằng RAGAS (tốn lượt gọi LLM)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("summarize", help="Tổng hợp lại kết quả (sau khi chấm tay / chấm RAGAS)")
    p.add_argument("--grades", help="File chấm tay (mặc định results/manual_grading.csv)")
    p.add_argument("--ragas", action="store_true", help="Chấm RAGAS cho answers.jsonl đã có")
    p.set_defaults(func=cmd_summarize)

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
    args.func(args)


if __name__ == "__main__":
    main()
