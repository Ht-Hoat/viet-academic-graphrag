# Hướng dẫn tái lập môi trường, dữ liệu và kết quả

Tài liệu này mô tả cách cài đặt môi trường sạch, tái tạo `data/` và `index/` an toàn (tránh gọi API trả phí ngoài ý muốn), cách kèm hoặc chia sẻ `results/`, và cách bảo vệ secrets.

> Trạng thái `.git` hỏng của thư mục làm việc cũ và lưu ý CRLF: xem mục 5 bên dưới.

## 1. Môi trường Python và cài đặt tái lập

- **Phiên bản Python**: `3.11` – `3.12` (đã kiểm tra trên **Python 3.11.9**, Windows). Một số gói đã ghim (`numpy==2.4.6`, `pandas==3.1.2`, `streamlit==1.69.0`, `altair==6.4.0`, `langchain-core==1.9.6`) yêu cầu Python `>=3.11`.
- **File ghim phiên bản**: `requirements.txt` ghim chính xác `==` cho toàn bộ 19 phụ thuộc trực tiếp (bao gồm `altair==6.4.0` dùng trực tiếp trong `app.py` và `neo4j==5.28.8` tương thích với `neo4j:5.26-community` trong `docker-compose.yml`).
- **Tương thích encoding Windows (`cp1252`)**: chú thích trong `requirements.txt` dùng thuần ASCII để `pip` (kể cả pip 24 trên Windows Python 3.11 khi không bật `PYTHONUTF8`) đọc file không gặp `UnicodeDecodeError`.

### Tạo môi trường riêng và cài đặt

PowerShell (Windows):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

- Nếu chỉ chạy CPU và muốn bản cài nhẹ hơn, có thể cài `torch` bản CPU trước khi cài `requirements.txt` (khi kiểm tra trên Windows, `pip` đã chọn `torch 2.16.0+cpu`).
- Gọi Streamlit qua `python -m streamlit run app.py` trên Windows để tránh trường hợp Windows chặn file `streamlit.exe`.
- Lưu ý tương thích `ragas==0.3.9` với `langchain-community==0.4.2`: import trực tiếp `ragas` sẽ báo thiếu `langchain_community.chat_models.vertexai`, nhưng module `src/evaluation/ragas_eval.py` đã có `_patch_removed_vertexai()` để xử lý tự động trước khi khởi tạo metric. Không import trực tiếp `ragas` bên ngoài `src.evaluation.ragas_eval`.

### Kiểm tra sau cài đặt trên bản sạch (không tốn API, không đụng dữ liệu thật)

Trên bản clone sạch, `data/demo/` chưa tồn tại (đã có trong `.gitignore`), vì vậy cần chạy `demo --offline` **trước** khi gọi `ask` trên `data/demo`:

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m src.cli demo --offline
.venv\Scripts\python.exe -m src.cli --data-dir data/demo --embedding hash --reranker lexical ask "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?" --retrieval-only
.venv\Scripts\python.exe -m streamlit --version
```

Nếu đã có `data/processed/`, `data/index/` và `data/graph/` của bộ dữ liệu thật, có thể kiểm tra thêm (chỉ đọc):

```powershell
.venv\Scripts\python.exe -m src.cli stats
```

Nếu muốn chạy thử pipeline mẫu vào thư mục riêng mà không đụng `data/demo/` hiện có, dùng `.tmp_demo/` (đã được thêm vào `.gitignore`):

```powershell
.venv\Scripts\python.exe -m src.cli --data-dir .tmp_demo --embedding hash --reranker lexical prepare --sample
.venv\Scripts\python.exe -m src.cli --data-dir .tmp_demo --embedding hash index
.venv\Scripts\python.exe -m src.cli --data-dir .tmp_demo build-graph --sample
.venv\Scripts\python.exe -m src.cli --data-dir .tmp_demo communities --no-llm
.venv\Scripts\python.exe -m src.cli --data-dir .tmp_demo --embedding hash --reranker lexical evaluate --questions data/eval/sample_questions.json --retrieval-only
```

`pytest` dùng fixture trong `tests/conftest.py`: mỗi test chạy trong `tmp_path`, xoá các biến API key khỏi môi trường và dùng backend giả lập (`hash`, `lexical`, `memory`). 7 test trong `tests/test_graph_store.py` được bỏ qua trừ khi đặt `NEO4J_TEST_URI`.

---

## 2. Tạo lại `data/` và `index/` an toàn

| Thư mục / file | Git | Cách tạo lại | Tốn API LLM? |
|---|---|---|---|
| `data/pdfs/*.pdf` | Bỏ qua (bản quyền) | Chép lại PDF theo danh mục trong `data/sources.csv` | Không |
| `data/processed/` (`pages.jsonl`, `chunks.jsonl`, `corpus_report.json`) | Bỏ qua | `python -m src.cli prepare` (giữ `CHUNK_SIZE=512`, `CHUNK_OVERLAP=50`) | Không |
| `data/index/` (`chunks.jsonl`, `vectors.npy`, `meta.json`) | Bỏ qua | `python -m src.cli index` (tải `BAAI/bge-m3` ~2 GB lần đầu, `dim=1024`) | Không |
| `data/graph/extractions.jsonl` | **Nên giữ / commit** | Cache kết quả trích xuất LLM (`gpt-4o-mini`, `PROMPT_VERSION=v1`) | Có nếu mất cache |
| `data/graph/communities.json` | **Nên giữ / commit** | Cache tóm tắt cụm Leiden | Có nếu mất cache (dùng `--no-llm` nếu chỉ cần dự phòng) |
| `data/graph/graph.json` | Bỏ qua | Tạo lại từ `chunks.jsonl` + cache `extractions.jsonl` (xem cảnh báo bên dưới) | Không nếu khớp cache |
| `data/graph/entity_vectors.npz` | Bỏ qua | Tự sinh lại khi chạy truy hồi GraphRAG bằng `BAAI/bge-m3` | Không |
| `data/graph_rules/` | Bỏ qua | `python -m src.cli build-graph --extractor rules` | Không |

### Cảnh báo quan trọng để không tốn quota API ngoài ý muốn

1. **Khoá cache `unit_id`** trong `src/graph/extract.py` được băm từ `chunk_ids | PROMPT_VERSION | model`. Với kho hiện tại:
   - `PROMPT_VERSION=v1`
   - `EXTRACT_MODEL=gpt-4o-mini`
   - `CHUNK_SIZE=512`, `CHUNK_OVERLAP=50`, `EXTRACT_UNIT_CHARS=1500`
   - Kiểm chứng: `data/processed/chunks.jsonl` (2.723 chunk, 843 đơn vị) khớp đầy đủ với cache `data/graph/extractions.jsonl` (`missing=0`).
2. Nếu đổi `EXTRACT_MODEL`, `PROMPT_VERSION`, hoặc tham số chia chunk/đơn vị, lệnh `build-graph` sẽ coi là cache miss và **gọi API LLM trả phí**.
3. Trước khi chạy `build-graph` trên bộ dữ liệu mới, luôn chạy:
   ```powershell
   python -m src.cli build-graph --dry-run
   ```
4. Để tạo lại `data/graph/graph.json` hoàn toàn offline từ cache đã có mà không cần `LLM_API_KEY`, dùng hàm `aggregate()` + `write_graph()` trong `src/graph/extract.py` trên `chunks.jsonl` và `ExtractionCache("data/graph/extractions.jsonl")`, hoặc sao lưu `data/graph/graph.json` trước khi ghi đè.

---

## 3. Cách kèm, đóng gói cục bộ và tái tính `results/`

Trong `.gitignore`, `results/*` mặc định bị bỏ qua (chỉ giữ `results/.gitkeep`), `data/pdfs/*` và `data/pdfs.zip` bị bỏ qua.

- **Nên commit (bằng `git add -f`) các bản tổng hợp gọn, đã đối chiếu với báo cáo**:
  - `results/summary.md`, `results/summary.json`
  - `results/manual_grading.csv`
  - `results/cham_tay/cham_ABC.csv`, `results/cham_tay/khoa_ABC.csv`, `results/cham_tay/can_xem_lai.md`
  - `results/global_rerun/auto/summary.{json,md}`, `results/global_rerun/forced/summary.{json,md}`
  - `results/kg_eval/bao_cao.md`, `results/kg_eval/ket_qua.json`, `results/kg_eval/loi_tung_doan.csv`
- **Các file đầu vào cho `summarize` và bảng mục 5 (đã tối giản khi đóng gói cục bộ)**:
  - `results/answers.jsonl`, `results/global_rerun/auto/answers.jsonl`, `results/global_rerun/forced/answers.jsonl`: giữ nguyên toàn bộ trường tính điểm và siêu dữ liệu (`question_id`, `method`, `method_key`, `type`, `question`, `ground_truth`, `answer`, `sources`, `chunks` chỉ gồm `id/page/source`, `latency`, `timings`, `search_type`, `seed_entities`, `graph_paths`, `communities`, `initial_ranks`, `map_filtered`, `source_hit`, `evidence_hit`, `ragas`, `error`); **rút gọn** `contexts` thành `[]` kèm `"contexts_redacted": true` và `"contexts_count"` để loại bỏ trích đoạn thô có bản quyền và 115 email tác giả nằm trong `contexts` của `results/answers.jsonl`.
  - `results/global_rerun/auto/manual_grading.csv`, `results/global_rerun/forced/manual_grading.csv`: kèm đủ để tái chạy `summarize` trên cả hai thư mục `global_rerun`.
  - `data/processed/corpus_report.json`: chuẩn hoá trường `documents[*].path` từ đường dẫn cá nhân Windows cũ thành đường dẫn tương đối `data/pdfs/<source>`, giữ nguyên toàn bộ số liệu thống kê mục 3 / mục 5.1.
  - *Giới hạn của bản tối giản*: `python -m src.cli summarize` offline tái lập nguyên vẹn mọi bảng điểm, nhưng để chấm lại RAGAS hoặc tính lại `evidence_hit` từ văn bản ngữ cảnh thô cần tái tạo lại ngữ cảnh từ `data/pdfs/`.
- **Đóng gói ZIP cục bộ bằng danh sách cho phép (allowlist)**:
  - Đặt file ZIP **ngoài** repo (ví dụ `..\viet-academic-graphrag-muc14-package-YYYYMMDD.zip`).
  - Bao gồm: toàn bộ file tracked của repo (kể cả thay đổi chưa commit), `.streamlit/config.toml`, `tests/test_ui.py`, `docs/TAI_LAP.md`, và các file đầu vào `results/` + `data/processed/corpus_report.json` nêu trên.
  - **Loại trừ tuyệt đối**: `.git/`, `.env`, `.env.*` (trừ `.env.example`), `data/pdfs/*.pdf`, `data/pdfs.zip`, `data/eval/kg_gold/van_ban_sach/`, `.venv/`, `.tmp_demo/`, `data/demo/`, `__pycache__/`, `.pytest_cache/`.
- **Tái tính bảng tổng hợp offline (sau khi giải nén vào thư mục sạch)**:
  ```powershell
  python -m src.cli summarize
  python -m src.cli --results-dir results/global_rerun/auto summarize
  python -m src.cli --results-dir results/global_rerun/forced summarize
  ```
- **Chạy thí nghiệm mới**: luôn chỉ định `--results-dir` riêng (đặt **trước** tên lệnh), ví dụ:
  ```powershell
  python -m src.cli --results-dir results/thu_nghiem evaluate --methods graph --retrieval-only
  ```
  Tránh chạy `evaluate` trực tiếp vào `results/` để không ghi đè kết quả chính. (Nếu vô tình chạy lại, code sẽ tự sao lưu bản cũ thành `*.cu_<thời điểm>.*`.)

---

## 4. Bảo vệ secrets và dữ liệu nhạy cảm

- **Không bao giờ commit** `.env`, `.env.*` (trừ `.env.example`), `*.pem`, `*.key` — đã được chặn trong `.gitignore`.
- **Không dán API key** vào mã nguồn, báo cáo, file log, issue, PR hoặc ảnh chụp màn hình.
- Nếu máy hiện tại đang có `.env` chứa `LLM_API_KEY`:
  - Khi bàn giao repo hoặc nén ZIP gửi người khác, **loại trừ `.env`**, `.venv/`, `.tmp_demo/`, `data/pdfs/`, `data/pdfs.zip`, và `data/eval/kg_gold/van_ban_sach/`.
  - Nếu nghi ngờ key đã lộ (ví dụ gửi nhầm `.env` trong ZIP hoặc chat), thu hồi và xoay vòng key (rotate) ngay trên trang nhà cung cấp (OpenAI / Groq / Google AI Studio).
- Với `docker-compose.yml`: mật khẩu mặc định `neo4j/graphrag123` chỉ dành cho Neo4j chạy cục bộ trên máy cá nhân. Nếu mở cổng ra mạng hoặc máy chủ chung, bắt buộc đổi `NEO4J_PASSWORD` trong `.env`.
- Biến `RAGAS_DO_NOT_TRACK=true` được tự động đặt trong `src/evaluation/ragas_eval.py`, và `gatherUsageStats = false` đã đặt trong `.streamlit/config.toml` để hạn chế gửi telemetry ra ngoài.
- Khi cần chia sẻ gói nộp, kiểm tra nhanh trước khi gửi:
  - Không có `.env` ngoài `.env.example`.
  - Không có chuỗi dạng `sk-...`, `gsk_...`, `AIza...`, `ghp_...` trong mã nguồn và tài liệu.

---

## 5. Trạng thái `.git` hỏng và lưu ý đối chiếu CRLF

- File `.git` trong thư mục làm việc cũ (`hung-graphrag-wip-8edd56/hung-graphrag-wip-8edd56/.git`) là **file trỏ git worktree bị hỏng**:
  ```
  gitdir: C:/Users/Admin/Downloads/viet-academic-graphrag/.git/worktrees/hung-graphrag-wip-8edd56
  ```
  Đường dẫn gốc trên không tồn tại trên máy này. Bản sao lưu nguyên vẹn của file metadata `.git` đã được giữ tại `..\.git-metadata-backup-20261226`, và file `.git` gốc được để nguyên.
- Đối chiếu chỉ đọc với remote `https://github.com/Ht-Hoat/viet-academic-graphrag.git`:
  - Chuỗi `8edd56` trong tên thư mục worktree không xuất hiện trong tên nhánh, tag hay commit hash trên remote (không đủ cơ sở để coi `8edd56` là một commit hay nhánh cụ thể).
  - Commit `d00e949d8628c1287383f28eb17424ebaaa528df` là mốc nội dung gần nhất được tìm thấy trên remote, hiện có hai nhánh cùng trỏ tới (`rebuild/graphrag` và `feature/do-thi-khong-llm`). Vì vậy **không** thể khẳng định chắc chắn `HEAD` hoặc nhánh gốc của worktree cũ chỉ từ remote.
  - Không tự ý ghi đè `.git`, `reset`, tạo lịch sử giả hay `push`.
- **Khác biệt xuống dòng (CRLF / LF)**:
  - Trên Windows, Git thường dùng `core.autocrlf=true`, nên nhiều file văn bản ở working tree có `CRLF` (`\r\n`) trong khi object trong repo lưu `LF` (`\n`).
  - Điều này làm công cụ so sánh hash từng byte hoặc `git diff` thông thường có thể hiển thị khác biệt dù nội dung thực tế không đổi.
  - Để kiểm tra **chỉ** khác biệt nội dung thực sự (bỏ qua khác biệt xuống dòng), chạy:
    ```powershell
    git diff --ignore-cr-at-eol
    git diff --ignore-cr-at-eol --stat
    ```
- **Khôi phục an toàn bằng bản clone Git độc lập**:
  - Clone `https://github.com/Ht-Hoat/viet-academic-graphrag.git` vào một thư mục mới riêng biệt (không ghi đè thư mục cũ), tạo nhánh local mới từ `d00e949` (như một mốc nền gần nhất theo nội dung, không khẳng định là `HEAD` gốc), rồi đồng bộ có chọn lọc mã nguồn, tài liệu, dữ liệu được phép và test cục bộ sau khi kiểm tra secret.
  - Nếu sau này còn truy cập được máy gốc (`C:/Users/Admin/Downloads/viet-academic-graphrag`), đối chiếu lại branch/commit thực tế của worktree cũ trước khi hợp nhất hoặc push.
