"""Cấu hình chung cho cả 3 pipeline.

Mọi giá trị đọc từ file .env (nếu có), không có thì dùng mặc định bên dưới. Ba pipeline dùng chung
một bộ tham số chunking / embedding / LLM / top-k để so sánh công bằng — chỉ khâu truy hồi khác nhau.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # chưa cài python-dotenv vẫn đọc được biến môi trường
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    value = _env(name)
    return default if not value else value.lower() in ("1", "true", "yes", "on")


# ===== Đường dẫn =====
# Dữ liệu mẫu và bộ câu hỏi mẫu luôn nằm trong repo; dữ liệu sinh ra thì đổi chỗ được bằng set_data_root()
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_corpus"
SAMPLE_QUESTIONS = PROJECT_ROOT / "data" / "eval" / "sample_questions.json"


def set_data_root(data_dir, results_dir=None):
    """Đặt lại thư mục dữ liệu và mọi đường dẫn suy ra từ nó (dùng cho test và tham số --data-dir)."""
    global DATA_DIR, PDF_DIR, PROCESSED_DIR, PAGES_FILE, CHUNKS_FILE, CORPUS_REPORT, INDEX_DIR
    global GRAPH_DIR, EXTRACTION_CACHE, GRAPH_FILE, COMMUNITIES_FILE, ENTITY_VECTORS_FILE
    global RULES_GRAPH_DIR, RULES_GRAPH_FILE, RULES_COMMUNITIES_FILE
    global EVAL_DIR, EVAL_QUESTIONS, KG_GOLD_DIR, RESULTS_DIR
    DATA_DIR = Path(data_dir)
    PDF_DIR = DATA_DIR / "pdfs"
    PROCESSED_DIR = DATA_DIR / "processed"
    PAGES_FILE = PROCESSED_DIR / "pages.jsonl"            # văn bản đã làm sạch, mỗi dòng một trang
    CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"          # chunk dùng chung cho cả 3 pipeline
    CORPUS_REPORT = PROCESSED_DIR / "corpus_report.json"  # thống kê + lỗi từng tài liệu (đưa vào báo cáo)
    INDEX_DIR = DATA_DIR / "index"                        # vector index
    GRAPH_DIR = DATA_DIR / "graph"
    EXTRACTION_CACHE = GRAPH_DIR / "extractions.jsonl"    # cache trích xuất — nên commit để khỏi tốn quota
    GRAPH_FILE = GRAPH_DIR / "graph.json"                 # đồ thị của backend "memory"
    COMMUNITIES_FILE = GRAPH_DIR / "communities.json"
    ENTITY_VECTORS_FILE = GRAPH_DIR / "entity_vectors.npz"
    RULES_GRAPH_DIR = DATA_DIR / "graph_rules"            # đồ thị đối chứng dựng bằng luật, không dùng LLM
    RULES_GRAPH_FILE = RULES_GRAPH_DIR / "graph.json"
    RULES_COMMUNITIES_FILE = RULES_GRAPH_DIR / "communities.json"
    EVAL_DIR = DATA_DIR / "eval"
    EVAL_QUESTIONS = EVAL_DIR / "questions.json"
    KG_GOLD_DIR = EVAL_DIR / "kg_gold"                    # nhãn người gán để chấm đồ thị (kg-sample / kg-eval)
    # Thư mục dữ liệu mặc định → kết quả ở results/; thư mục khác (VD data/demo) → kết quả nằm ngay bên trong nó
    default_results = PROJECT_ROOT / "results" if DATA_DIR == PROJECT_ROOT / "data" else DATA_DIR / "results"
    RESULTS_DIR = Path(results_dir) if results_dir else default_results


set_data_root(_env("DATA_DIR") or PROJECT_ROOT / "data", _env("RESULTS_DIR") or None)

# ===== LLM (gọi qua API) =====
# Chọn nhà cung cấp + model trong .env, không cần sửa code. Xem .env.example.
LLM_PROVIDER = _env("LLM_PROVIDER").lower()        # "groq" | "openai" | "gemini"
LLM_MODEL = _env("LLM_MODEL")                      # tên model của nhà cung cấp đã chọn
LLM_API_KEY = _env("LLM_API_KEY")                  # bỏ trống thì đọc GROQ_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY
LLM_BASE_URL = _env("LLM_BASE_URL")                # chỉ cho provider "openai" dùng dịch vụ tương thích OpenAI
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.1)
LLM_REQUESTS_PER_MINUTE = _int("LLM_REQUESTS_PER_MINUTE", 30)
LLM_MAX_RETRIES = _int("LLM_MAX_RETRIES", 3)
# Trích xuất đồ thị tốn nhiều lượt gọi nhất → có thể dùng model rẻ hơn; RAGAS chấm điểm nên dùng model mạnh
EXTRACT_MODEL = _env("EXTRACT_MODEL") or LLM_MODEL
JUDGE_MODEL = _env("JUDGE_MODEL") or LLM_MODEL

# ===== Embedding (chạy trên máy, không tốn quota) =====
# "sentence-transformers" để chạy thật; "hash" chỉ để chạy test / thử nhanh, không dùng cho thực nghiệm
EMBEDDING_BACKEND = _env("EMBEDDING_BACKEND", "sentence-transformers").lower()
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DEVICE = _env("EMBEDDING_DEVICE", "cpu")
EMBEDDING_BATCH_SIZE = _int("EMBEDDING_BATCH_SIZE", 16)

# ===== Làm sạch tài liệu & chunking =====
CHUNK_SIZE = _int("CHUNK_SIZE", 512)              # số ký tự mỗi chunk
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 50)         # số ký tự chồng lấn giữa 2 chunk liền nhau
MIN_PAGE_CHARS = _int("MIN_PAGE_CHARS", 40)       # bỏ trang gần trống (bìa, trang trắng, trang chỉ có hình)
HEADER_FOOTER_RATIO = _float("HEADER_FOOTER_RATIO", 0.5)  # dòng đầu/cuối trang lặp ở ≥ 50% số trang → header/footer
CUT_REFERENCES = _bool("CUT_REFERENCES", True)    # bỏ phần "Tài liệu tham khảo" ở cuối bài

# ===== Truy hồi =====
TOP_K_NAIVE = _int("TOP_K_NAIVE", 30)            # chỉ Naive RAG
TOP_K_FINAL = _int("TOP_K_FINAL", 5)              # Re-ranking và phần vector của GraphRAG Local
TOP_K_RETRIEVE = _int("TOP_K_RETRIEVE", 50)       # số ứng viên lấy từ vector search cho bước re-ranking

# ===== Re-ranking =====
RERANKER_BACKEND = _env("RERANKER_BACKEND", "cross-encoder").lower()  # "cross-encoder" | "lexical" (chỉ để test)
RERANK_MODEL = _env("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_MAX_LENGTH = _int("RERANK_MAX_LENGTH", 512)
RERANK_BATCH_SIZE = _int("RERANK_BATCH_SIZE", 16)

# ===== GraphRAG — lưu đồ thị =====
GRAPH_BACKEND = _env("GRAPH_BACKEND", "memory").lower()  # "memory" (không cần cài gì) | "neo4j"
NEO4J_URI = _env("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = _env("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = _env("NEO4J_PASSWORD", "graphrag123")   # trùng docker-compose.yml, Neo4j chỉ chạy trên máy
NEO4J_DATABASE = _env("NEO4J_DATABASE") or None

# ===== GraphRAG — dựng đồ thị (offline) =====
EXTRACT_UNIT_CHARS = _int("EXTRACT_UNIT_CHARS", 1500)  # gộp chunk liền nhau tới ngưỡng này cho 1 lần gọi LLM

# Loại thực thể / quan hệ cố định cho lĩnh vực NLP tiếng Việt — đồ thị nhất quán hơn nhãn tự do
ENTITY_TYPES = {
    "PERSON": "người, tác giả, nhóm tác giả",
    "ORG": "tổ chức, trường, viện, phòng nghiên cứu, công ty",
    "PAPER": "bài báo, công trình, giáo trình (VD: Devlin et al. 2018)",
    "METHOD": "mô hình, phương pháp, thuật toán, kiến trúc (VD: PhoBERT, Transformer, CRF)",
    "TOOL": "công cụ, thư viện, phần mềm (VD: VnCoreNLP, underthesea)",
    "DATASET": "bộ dữ liệu, kho ngữ liệu, benchmark (VD: UIT-ViQuAD, VLSP 2016)",
    "METRIC": "độ đo đánh giá (VD: F1, BLEU, ROUGE)",
    "TASK": "bài toán, nhiệm vụ (VD: nhận dạng thực thể, tách từ, tóm tắt văn bản)",
    "CONCEPT": "khái niệm, thuật ngữ khác",
}
RELATION_TYPES = {
    "là_một": "A là một loại / trường hợp của B",
    "thành_phần_của": "A là thành phần / bộ phận của B",
    "sử_dụng": "A sử dụng / dựa trên B",
    "cải_tiến": "A cải tiến / mở rộng B",
    "đề_xuất": "A (người, bài báo, tổ chức) đề xuất / phát triển B",
    "tác_giả_của": "A là tác giả của B",
    "thuộc_về": "A thuộc / làm việc tại B",
    "huấn_luyện_trên": "A được huấn luyện trên dữ liệu B",
    "đánh_giá_trên": "A được đánh giá trên bộ dữ liệu / độ đo B",
    "giải_quyết": "A được dùng cho bài toán B",
    "so_sánh_với": "A được so sánh với B",
    "liên_quan_đến": "quan hệ khác (chỉ dùng khi không có nhãn phù hợp)",
}
LEIDEN_RESOLUTION = _float("LEIDEN_RESOLUTION", 1.0)
MIN_COMMUNITY_SIZE = _int("MIN_COMMUNITY_SIZE", 3)

# ===== GraphRAG — truy hồi (online) =====
GRAPH_HOPS = _int("GRAPH_HOPS", 2)                # số bước mở rộng từ thực thể xuất phát
MAX_SEED_ENTITIES = 5                             # số thực thể trong câu hỏi dùng làm điểm xuất phát
MAX_NODE_DEGREE = 50                              # không đi xuyên node có quá nhiều cạnh (hub)
PATHS_PER_SEED = 20                               # số đường tối đa mỗi độ dài, mỗi thực thể xuất phát
MAX_GRAPH_PATHS = _int("MAX_GRAPH_PATHS", 15)     # số đường quan hệ đưa vào ngữ cảnh
MAX_GRAPH_CHUNKS = _int("MAX_GRAPH_CHUNKS", 5)    # số chunk lấy thêm qua đồ thị (ngoài top-k vector)
MAX_CONTEXT_CHARS = _int("MAX_CONTEXT_CHARS", 12000)
ENTITY_LINK_MIN_SIM = 0.75                        # ngưỡng cosine khi nối thực thể bằng embedding
READ_ONLY_CACHE = _bool("READ_ONLY_CACHE", False) # True → cấm ghi đè entity_vectors.npz (an toàn khi đọc cache gốc)
GLOBAL_TOP_COMMUNITIES = _int("GLOBAL_TOP_COMMUNITIES", 5)
GLOBAL_MIN_SCORE = 20                             # bỏ ý trả lời một phần có điểm hữu ích thấp hơn ngưỡng
# "auto": LLM phân loại từng câu hỏi; "local" / "global": ép một chế độ (thí nghiệm tách lỗi định tuyến khỏi chất
# lượng Global search). Global không cụm nào đủ điểm thì vẫn quay về Local.
GRAPH_SEARCH_MODE = _env("GRAPH_SEARCH_MODE", "auto").lower()
# Thực thể có mặt ở từ tỉ lệ tài liệu này trở lên và thường viết thường bị coi là chung chung (src/graph/generic.py).
# Chỉ các phương pháp thí nghiệm dùng bộ lọc; GraphRAG gốc giữ nguyên để kết quả đã công bố chạy lại được.
GENERIC_DOC_RATIO = _float("GENERIC_DOC_RATIO", 0.25)

# ===== Đánh giá =====
METHODS = {"naive": "Naive RAG", "rerank": "RAG + Re-ranking", "graph": "GraphRAG"}
# Bản thí nghiệm: không nằm trong "all", chỉ chạy khi gọi đích danh (evaluate --methods graph_loc,rerank30,...)
EXPERIMENTS = {"naive12": "Naive RAG (12 đoạn)",
               "graph_loc": "GraphRAG (lọc từ chung)",
               "rerank30": "Re-ranking 30 (vector)",
               "graph30": "Re-ranking 30 (vector + đồ thị)",
               "graph60": "Re-ranking 50 + đồ thị 10",
               "graph30_facts": "Re-ranking 30 (vector + đồ thị + quan hệ)"}
EXPERIMENT_POOL = 30                              # số ứng viên đưa vào reranker, bằng nhau ở mọi bản
EXPERIMENT_GRAPH_CHUNKS = 10                      # trong đó tối đa bấy nhiêu đoạn lấy qua đồ thị
DEFAULT_METHODS = ("naive", "rerank", "graph")    # 3 pipeline chuẩn của thực nghiệm chính và mục 16
QUESTION_TYPES = ("single-hop", "multi-hop", "global")
RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
RAGAS_MAX_WORKERS = _int("RAGAS_MAX_WORKERS", 2)  # chấm song song ít thôi để không dính giới hạn API
