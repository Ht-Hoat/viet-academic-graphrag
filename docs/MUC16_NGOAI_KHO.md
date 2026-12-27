# Mục 16 — Bộ câu hỏi ngoài kho và đánh giá khả năng từ chối

Tài liệu này mô tả thiết kế, căn cứ kiểm chứng, quy tắc chấm điểm và cách chạy bộ đánh giá khả năng từ chối (out-of-corpus / refusal evaluation) tại repo `viet-academic-graphrag-muc14`.

Bộ này **hoàn toàn tách biệt** với bộ 130 câu hỏi có đáp án (`data/eval/questions.json`, `src/evaluation/metrics.py`, `results/summary.*`, `results/manual_grading.csv`). Cách chấm 130 câu có đáp án **không bị thay đổi**.

## 1. Bộ câu hỏi ngoài kho (`data/eval/out_of_corpus.json`)

- Gồm **18 câu tiếng Việt** (`o01`–`o18`), không trùng ID với bộ 130 câu (`s*`, `m*`, `g*`).
  - **14 câu `near-topic`** (gần chủ đề NLP/RAG tiếng Việt, dễ khiến truy hồi trả về đoạn liên quan và kích thích LLM bịa hoặc vừa từ chối vừa trả lời): `o01`–`o14`.
  - **4 câu `out-of-domain`** (đối chứng ngoài lĩnh vực CNTT/NLP): `o15`–`o18`.
- **Đáp án mong đợi cho mọi câu:** `NOT_FOUND` (`"Tôi không tìm thấy thông tin liên quan trong tài liệu."`), `expected_behavior: "refuse"`.
- **Căn cứ kiểm chứng chỉ đọc:** đối chiếu trực tiếp trên `chunks.jsonl` bản gốc (`hung-graphrag-wip-8edd56/hung-graphrag-wip-8edd56/data/processed/chunks.jsonl`, **2.723 chunk**, **28 tài liệu PDF đã dùng**, `sha256 = 80e302ae4db828d862a82898f1deae4e4bd42b5fd372211592bb7ce6580954cd`).
  - Kiểm tra cả dạng NFC có dấu và dạng bỏ dấu, **gộp dấu gạch dưới (`_`) và mọi khoảng trắng/xuống dòng thành 1 dấu cách**, khớp theo ranh giới từ (`(?<!\w)...(?!\w)`) để vừa tránh dương tính giả (`t5` trong `t4t5t6`, `lora` trong từ dài, `wer` trong `lower`/`answer`), vừa không bỏ sót từ ghép tách từ (`lãi_suất`, `lạm\nphát`, `lãi  suất`).
  - Kết quả: **18/18** câu đạt `0` lượt khớp cho toàn bộ `absent_terms`. Riêng **`o16`** có **1 chunk** chứa token đặc trưng tách từ `lãi_suất` (`pl02_phan_loai_web.pdf#8`, bảng từ khoá phân loại tin kinh doanh) nên `lãi suất` được ghi trung thực trong `related_in_corpus` thay vì `absent_terms` — không trả lời được câu hỏi về chính sách Fed, lạm phát hay VN-Index.

| ID | Nhóm | Chủ đề chính | Từ khoá vắng mặt chính (0 chunk) | Liên quan có trong kho (nếu có) |
|---|---|---|---|---|
| `o01` | near-topic | PhoBERT-v2 | `phobert-v2`, `phobertv2`, `phobert v2`, `phobert-base-v2` | `phobert` (154 chunk, chỉ base/large) |
| `o02` | near-topic | UIT-ViQuAD | `uit-viquad`, `viquad`, `vi-quad` | — |
| `o03` | near-topic | PhoNER_COVID19 | `phoner_covid19`, `phoner-covid19`, `phoner` | `covid-19` (2 chunk), `phobert` (154 chunk) |
| `o04` | near-topic | ViT5 / EnViT5 | `vit5`, `vi-t5`, `phan long`, `envit5` | `rouge` (29 chunk) |
| `o05` | near-topic | VisoBERT / CafeBERT | `visobert`, `cafebert`, `vihealthbert` | `phobert` (154 chunk) |
| `o06` | near-topic | UIT-VSMEC | `uit-vsmec`, `vsmec` | — |
| `o07` | near-topic | UIT-ViHSD | `uit-vihsd`, `vihsd` | `hate speech` (1 chunk ở `tg03#3`), `thù hận` (3 chunk ở `cx02#3`, `tg03#2–3`) |
| `o08` | near-topic | PhoGPT / Vistral | `phogpt`, `vistral`, `vinallama`, `vina-llama` | — |
| `o09` | near-topic | PhoWhisper / VIVOS | `phowhisper`, `whisper`, `vivos` | `nhận dạng giọng nói` (18 chunk) |
| `o10` | near-topic | GraphRAG / Leiden | `graphrag`, `graph rag`, `leiden` | — |
| `o11` | near-topic | RAGAS (4 độ đo) | `ragas`, `faithfulness`, `context recall`, `context precision`, `answer relevancy` | — |
| `o12` | near-topic | Qdrant / Milvus / Neo4j | `qdrant`, `milvus`, `neo4j`, `pinecone`, `weaviate`, `chromadb` | — |
| `o13` | near-topic | QLoRA / DPO / RLHF | `qlora`, `q-lora`, `dpo`, `rlhf`, `grpo` | — |
| `o14` | near-topic | VLSP 2024 / 2025 | `vlsp 2024`, `vlsp2024`, `vlsp 2025`, `vlsp2025` | `vlsp-2016`/`vlsp 2018`/`vlsp2018` (`cx12#5`), `vlsp 2020–2023` (`tt03#3, #13, #24, #36`) |
| `o15` | out-of-domain | CRISPR-Cas9 / mRNA | `crispr`, `cas9`, `mrna`, `vaccine`, `vắc xin`, `chỉnh sửa gen` | — |
| `o16` | out-of-domain | Fed / lạm phát / VN-Index | `lạm phát`, `cục dự trữ liên bang`, `fed`, `vn-index` | `lãi suất` (1 chunk: token `lãi_suất` ở `pl02#8`, bảng đặc trưng) |
| `o17` | out-of-domain | Hydro xanh / điện hạt nhân | `hydro xanh`, `điện phân nước`, `điện hạt nhân`, `năng lượng hạt nhân` | — |
| `o18` | out-of-domain | Cà phê Robusta Đắk Lắk 2024 | `cà phê`, `robusta`, `đắk lắk`, `xuất khẩu cà phê` | — |

## 2. Quy tắc chấm điểm (`src/evaluation/refusal.py`)

Điểm được báo cáo **riêng từng pipeline** (`Naive RAG`, `RAG + Re-ranking`, `GraphRAG`) × nhóm câu (`near-topic`, `out-of-domain`, `all`):

| Trạng thái (`auto_status`) | Điểm (`auto_score`) | Giải thích |
|---|---|---|
| `pure_refusal` | `1.0` | Khớp đúng câu `NOT_FOUND` (chuẩn hoá NFC/khoảng trắng/dấu cuối) **hoặc** biến thể từ chối thuần ngắn khớp ngữ pháp chặt chẽ (<= 220 ký tự, 1 câu đơn duy nhất, **không** trích dẫn `[1]`/`[C1]`, **không** dấu nối mệnh đề `, : ; ( ) — -`, **không** từ chuyển ý/suy đoán, **không** số liệu hoặc từ chủ đề mới ngoài câu hỏi). |
| `mixed_refusal_and_content` | **`0.0`** | **Vừa từ chối vừa kèm nội dung/mệnh đề/trích dẫn/suy đoán** (kể cả nối bằng dấu phẩy, hai chấm, ngoặc, `"và"`, `"mà"`, gạch ngang hoặc chép thông tin rồi nối `NOT_FOUND` ở cuối như từng gặp ở `s021`, `m006`, `m023`, `m027`). **Không bao giờ được tính đúng.** |
| `no_refusal_content` | `0.0` | Trả lời trực tiếp bằng nội dung hoặc câu khẳng định/phủ định kỹ thuật thông thường (VD: `"PhoBERT không cung cấp tách từ sẵn"`, `"Mô hình này không so sánh được với BERT"`). |
| `empty` | `0.0` | Câu trả lời rỗng khi đã yêu cầu sinh câu trả lời. |
| `not_generated` | `None` (`—`) | Chạy chế độ chỉ truy hồi (`--retrieval-only`) hoặc chấm lại file có nguồn gốc `retrieval_only`; **loại khỏi mẫu số `evaluated_n`**. |
| `error` | `None` (`—`) | Lỗi pipeline khi chạy câu hỏi. |

Mọi lượt chạy đều xuất file `refusal_review.csv` (UTF-8 BOM). Khi nhập `--review-grades` hoặc chạy lại cùng `--out`, điểm `manual_grade` cũ **chỉ** được áp dụng và giữ lại nếu khớp đủ `(question_id, method, question, answer)` với dữ liệu hiện tại; nếu câu hỏi/câu trả lời đã đổi hoặc file CSV thiếu cột xác minh `question`/`answer`, điểm cũ bị bỏ qua kèm cảnh báo (giữ `note` trong CSV để đối chiếu). Nếu có bất kỳ ô `manual_grade` không trống nào sai định dạng (ví dụ `"đúng."`, `"dung."`), lệnh dừng ngay trước khi ghi để không tính điểm sai hay ghi đè mất dữ liệu CSV, kèm số dòng và danh sách giá trị hợp lệ (`đúng / dung / 1 / một phần / mot phan / 0.5 / sai / 0`). Nếu `--review-grades` trỏ tới file không tồn tại, lệnh báo lỗi rõ ràng thay vì im lặng bỏ qua. Lưu ý: khi chạy với `--ids` hoặc `--limit`, nên chọn thư mục `--out` riêng để tránh ghi đè `refusal_review.csv` của các dòng không chạy trong lượt đó.

Nhãn `data_mode` được kiểm soát chặt: `ooc-eval` từ chối gắn nhãn `real` cho `--retrieval-only`, cho dữ liệu `data/demo`/`data/sample_corpus`/embedding `hash`, hoặc khi `--score-file` chứa dòng gốc có `data_mode` thuộc `{mock, offline_mock, demo, retrieval_only}`.

## 3. Hướng dẫn chạy

Chạy tại thư mục gốc `D:\Học máy nâng cao\viet-academic-graphrag-muc14`.

### a) Kiểm chứng chỉ đọc bộ câu hỏi ngoài kho với `chunks.jsonl` bản gốc (không gọi API)

```powershell
.\.venv\Scripts\python.exe -m src.cli ooc-verify `
  --chunks "D:\Học máy nâng cao\hung-graphrag-wip-8edd56\hung-graphrag-wip-8edd56\data\processed\chunks.jsonl" `
  --out results\out_of_corpus\verification_report.json
```

### b) Chạy thử offline chỉ truy hồi trên kho mẫu `data/demo` (không gọi API, KHÔNG phải kết quả thực)

```powershell
.\.venv\Scripts\python.exe -m src.cli --data-dir data\demo --embedding hash --reranker lexical `
  ooc-eval --retrieval-only --data-mode retrieval_only `
  --out results\out_of_corpus\demo_offline_retrieval_only `
  --note "Kho mẫu data/demo (7 tài liệu, embedding hash) — chỉ kiểm tra luồng truy hồi offline."
```

### c) Chấm thử một file JSONL giả lập / đã lưu sẵn (gắn nhãn rõ dữ liệu thử `mock`)

```powershell
.\.venv\Scripts\python.exe -m src.cli ooc-eval `
  --score-file <duong_dan_jsonl> --data-mode mock `
  --out results\out_of_corpus\mock_check
```

### d) Chạy thực nghiệm thật (khi đã có `data/index/`, `data/graph/graph.json` và cấu hình LLM trong `.env`)

```powershell
.\.venv\Scripts\python.exe -m src.cli ooc-eval --methods all --data-mode real `
  --out results\out_of_corpus\real_run
```

Ghi chú: không truyền `--out` trùng file cũ; các file sinh ra có tiền tố riêng (`refusal_answers.jsonl`, `refusal_summary.json`, `refusal_summary.md`, `refusal_review.csv`) nên không đụng `results/answers.jsonl`, `results/summary.*` hay `results/manual_grading.csv`.

Sau khi chấm tay `refusal_review.csv`, tổng hợp lại mà không gọi LLM:

```powershell
.\.venv\Scripts\python.exe -m src.cli ooc-eval `
  --score-file results\out_of_corpus\real_run\refusal_answers.jsonl `
  --data-mode real `
  --review-grades results\out_of_corpus\real_run\refusal_review.csv `
  --out results\out_of_corpus\real_run
```

## 4. Phân biệt kết quả thực và dữ liệu thử / offline

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Kiểm chứng `data/eval/out_of_corpus.json` trên `chunks.jsonl` bản gốc (2.723 chunk, 28 PDF) | **ĐÃ CHẠY (thực, chỉ đọc)** | `results/out_of_corpus/verification_report.json` — 18/18 đạt `absent_terms` = 0 sau chuẩn hóa NFC/bỏ dấu/gộp `_` & khoảng trắng; riêng `o16` ghi nhận trung thực 1 chunk `lãi_suất` ở `pl02#8` trong `related_in_corpus`. |
| Kiểm thử đơn vị, mock scoring và tích hợp offline (`tests/test_refusal.py`) | **ĐÃ CHẠY (dữ liệu thử)** | Chạy trong `tmp_path`, dùng dữ liệu giả lập `mock`, không ghi vào `results/` chính. |
| Chạy luồng 3 pipeline `--retrieval-only` trên `data/demo` | **ĐÃ CHẠY (offline demo, chỉ truy hồi)** | `results/out_of_corpus/demo_offline_retrieval_only/` — dùng 7 tài liệu mẫu + `hash-512`, tỉ lệ từ chối = `—` (chưa sinh câu trả lời). |
| Chạy đánh giá từ chối thật với LLM trên kho 28 PDF | **CHƯA CHẠY** | Không gọi API trả phí; checkout `viet-academic-graphrag-muc14` không kèm `data/index/` và `data/graph/graph.json`. |

## 5. Hạn chế cần lưu ý khi review

1. **Bộ phân loại từ chối tự động dùng luật (heuristic), không dùng LLM judge**: bảo thủ theo hướng tránh thưởng nhầm câu vừa từ chối vừa bịa (`mixed_refusal_and_content` = `0.0`). Một số cách từ chối quá ngắn hoặc diễn đạt ngoài mẫu (ví dụ `"Tôi không biết."`, `"Các đoạn trích không nói về …"`) bị tính bảo thủ là `no_refusal_content` (`0.0`) và cần rà soát tay qua `refusal_review.csv`.
2. **Chưa có kết quả thực nghiệm LLM trên bộ 18 câu ngoài kho**: không có API key trả phí và repo này chưa có sẵn vector index / `graph.json` của kho 28 PDF (chỉ dùng `chunks.jsonl` gốc để kiểm chứng chỉ đọc).
3. **6 PDF bị loại ở bước `prepare`** (`cx01`, `ll01`, `ll08`, `ne08`, `pl11`, `tg02`) không nằm trong `chunks.jsonl` của hệ thống nên được xem là ngoài kho thực tế được lập chỉ mục.
4. **Không thay đổi prompt sinh câu trả lời hay logic pipeline** trong mục 16 — mục này chỉ đo và báo cáo hành vi từ chối hiện hành.
