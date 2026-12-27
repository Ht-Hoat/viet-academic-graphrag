# Hỏi–đáp tài liệu học thuật tiếng Việt: Naive RAG vs RAG + Re-ranking vs GraphRAG rút gọn

Đề tài Nhóm 7 — nghiên cứu và so sánh các kỹ thuật RAG nâng cao (GraphRAG) cho hệ thống hỏi–đáp tài liệu học
thuật tiếng Việt, lĩnh vực **xử lý ngôn ngữ tự nhiên tiếng Việt**.

**Bộ đánh giá chính gồm 130 câu** trong `data/eval/questions.json`. Bốn thành viên chấm tay theo hình thức chấm mù trên mẫu 74 câu, trong đó 73 câu đủ điểm. Chủ dự án xác nhận chấm tay, không dùng AI. Xem [báo cáo, mục 5.4](docs/BAO_CAO.md) để biết cách tính trọng số. Điểm do tác tử AI chấm thử trên 100 câu cũ chỉ dùng để đối chiếu.

Ba phương pháp dùng chung cách chia đoạn, embedding và LLM. Ngân sách ngữ cảnh khác nhau. Naive mặc định lấy 30 đoạn (kết quả lịch sử dùng 5), Re-ranking giữ 5 đoạn, còn GraphRAG rút gọn có thể bổ sung đoạn và quan hệ.

| Pipeline | Truy hồi |
|---|---|
| Naive RAG | câu hỏi → embedding → top-30 chunk gần nhất (`TOP_K_NAIVE=30`) |
| RAG + Re-ranking | top-50 chunk → cross-encoder chấm lại → giữ top-5 |
| GraphRAG | Local: thực thể trong câu hỏi → đường quan hệ trên đồ thị tri thức → chunk bằng chứng (+ top-5 vector). Global: tóm tắt các cụm (Leiden) → map-reduce |

```
OFFLINE:  PDF → làm sạch (NFC, header/footer, nối dòng) → chunk ──→ embedding → vector index
                                                              └──→ LLM trích thực thể–quan hệ → đồ thị → Leiden → tóm tắt cụm
ONLINE:   câu hỏi → truy hồi (theo pipeline) → ngữ cảnh → LLM trả lời kèm nguồn [1][2]
```

## Chạy thử ngay (không cần API key, không tải model)

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m src.cli demo --offline
python -m src.cli --data-dir data/demo ask "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?" --retrieval-only
python -m streamlit run app.py -- --data-dir data/demo
```

`demo --offline` chạy toàn bộ quy trình trên kho mẫu 7 tài liệu (`data/sample_corpus/`) với embedding giả lập —
chỉ để kiểm tra hệ thống chạy được, **không dùng làm kết quả thực nghiệm**.

## Chạy thật

1. **Chọn LLM**: `copy .env.example .env` rồi điền `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`.
2. **Tài liệu**: bỏ PDF vào `data/pdfs/`, ghi nguồn vào `data/sources.csv`.
3. Chạy lần lượt:

```bash
python -m src.cli prepare                  # làm sạch + chunk; in bảng tài liệu bị loại (scan, lỗi font...)
python -m src.cli index                    # embedding bge-m3 (lần đầu tải ~2 GB)
python -m src.cli build-graph --dry-run    # ước tính số lượt gọi LLM / token
python -m src.cli build-graph --limit 20   # chạy thử, đọc kết quả rồi mới chạy toàn bộ
python -m src.cli build-graph              # có cache: dừng giữa chừng thì chạy lại để làm tiếp
python -m src.cli communities
python -m src.cli ask "câu hỏi" --method all
python -m src.cli --results-dir results/lan_moi evaluate --ragas  # chọn thư mục mới cho mỗi lần chạy
python -m streamlit run app.py
```

Chi tiết từng bước, cách viết bộ câu hỏi và giải thích từng thành phần (để bảo vệ): [docs/HUONG_DAN.md](docs/HUONG_DAN.md).
Báo cáo: [docs/BAO_CAO.md](docs/BAO_CAO.md).

## Cấu trúc

```
src/
  config.py              mọi tham số, đọc từ .env
  llm.py                 gọi LLM (groq / openai / gemini), thử lại, giãn nhịp, đọc JSON
  data/loader.py         đọc PDF/txt, làm sạch, kiểm tra chất lượng
  data/chunker.py        chia chunk, chunk_id ổn định
  retrieval/             embedding, vector index (FAISS / numpy), re-ranker
  graph/extract.py       LLM trích thực thể–quan hệ, chuẩn hoá, cache, gộp đồ thị
  graph/communities.py   Leiden + tóm tắt cụm
  graph/memory_store.py  lưu đồ thị trong RAM (mặc định)
  graph/store.py         lưu đồ thị trên Neo4j (tuỳ chọn, docker compose up -d)
  pipelines/             naive_rag, rerank_rag, graph_rag, factory
  evaluation/            bộ câu hỏi, độ đo, RAGAS, chấm tay, chạy đánh giá
  cli.py                 dòng lệnh
app.py                   giao diện Streamlit
tests/                   python -m pytest
```

## Test

```bash
python -m pytest                                           # không cần mạng / API key / Neo4j
NEO4J_TEST_URI=bolt://localhost:7687 python -m pytest      # thêm test Cypher thật (XOÁ dữ liệu GraphRAG trong DB đó)
```

## Đồ thị ngoại tuyến và đánh giá bổ sung

- [Dựng và xem đồ thị ngoại tuyến](docs/KG_OFFLINE.md) và [hướng dẫn tái lập](docs/TAI_LAP.md).
- [Mục 16](docs/MUC16_NGOAI_KHO.md) kiểm tra từ chối trên 18 câu ngoài kho, tách riêng khỏi 130 câu chính.
- [Mục 17](docs/MUC17_TOKEN_F1.md) trình bày Token-F1 và chấm mù lịch sử. Các bảng 100 câu dùng bộ đáp án khác với bộ chính. Naive mặc định lấy 30 đoạn.
