# Hướng dẫn chạy và giải thích hệ thống

Tài liệu này đi theo đúng thứ tự làm, mỗi bước gồm: **làm gì → lệnh → kiểm tra gì → giải thích khi thầy hỏi**.

---

## 0. Cài đặt và chọn LLM

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Mở `.env`, điền 3 dòng (đổi nhà cung cấp sau này chỉ cần sửa 3 dòng này, không sửa code):

```
LLM_PROVIDER=groq        # hoặc openai / gemini
LLM_MODEL=<tên model>    # xem danh sách model đang có trên trang của nhà cung cấp
LLM_API_KEY=<key>
```

Kiểm tra: `python -m src.cli stats` in ra dòng `LLM: <provider> / <model>`.

**Khi thầy hỏi "dùng LLM gì, vì sao?"** — LLM chỉ dùng ở 3 chỗ: trích xuất đồ thị, sinh câu trả lời, RAGAS chấm
điểm. Ba pipeline dùng cùng một LLM để sinh câu trả lời nhưng khác ngân sách ngữ cảnh. Embedding, vector search,
re-ranking, đồ thị đều chạy trên máy.

---

## 1. Kho tài liệu — `prepare`

Bỏ 40–60 PDF NLP tiếng Việt vào `data/pdfs/`, ghi nguồn từng file vào `data/sources.csv`.

```bash
python -m src.cli prepare
```

Lệnh in bảng từng tài liệu: số trang giữ lại / tổng, số ký tự, và **lý do bị loại** nếu có:

| Cảnh báo | Nghĩa | Xử lý |
|---|---|---|
| không có lớp chữ | PDF scan ảnh | bỏ, hoặc tìm bản khác |
| lỗi font cũ TCVN3/VNI | chữ ra kiểu "Häc m¸y" | bỏ |
| ít dấu tiếng Việt | lỗi font hoặc tài liệu tiếng Anh | bỏ (đề tài là tài liệu tiếng Việt) |

Kết quả: `data/processed/chunks.jsonl` (chunk dùng chung), `data/processed/corpus_report.json` (thống kê — đưa vào
báo cáo). Muốn giữ cả file bị cảnh báo: `--keep-bad`.

**Kiểm tra bằng mắt**: mở `data/processed/pages.jsonl`, đọc ngẫu nhiên ~10 trang, so với PDF gốc (dấu đúng chưa,
header/footer đã hết chưa, câu có bị cắt vụn không).

**Giải thích các bước làm sạch** (`src/data/loader.py`):
1. *Chuẩn hoá NFC* — chữ "ệ" có 2 cách lưu (1 ký tự hoặc "e" + 2 dấu ghép). Không chuẩn hoá thì "Việt" ≠ "Việt"
   với máy, tìm kiếm và tên thực thể bị tách đôi.
2. *Bỏ header/footer* — dòng ở 2 dòng đầu/cuối trang lặp lại ở ≥ 50% số trang (tên tạp chí, số trang). Để lại
   thì chúng lọt vào mọi chunk, làm nhiễu tìm kiếm.
3. *Nối dòng* — PDF cắt câu theo độ rộng trang; nối lại thành đoạn, giữ xuống dòng ở cuối câu và gạch đầu dòng.
4. *Bỏ "Tài liệu tham khảo"* — toàn tên bài báo, làm nhiễu truy hồi và sinh thực thể rác trong đồ thị.
5. *Bỏ trang gần trống* — bìa, trang trắng.

**Chunking** (`src/data/chunker.py`): 512 ký tự, chồng lấn 50. Cắt ưu tiên ranh giới tự nhiên
(đoạn → dòng → câu → từ). Mỗi chunk thuộc đúng 1 trang để trích dẫn được trang. `chunk_id` = băm
(tên file | trang | nội dung NFC) nên cùng đoạn văn luôn cùng id ở mọi pipeline → khử trùng được khi GraphRAG
gộp chunk từ đồ thị với chunk từ vector search.

---

## 2. Vector index — `index`

```bash
python -m src.cli index
```

Tạo embedding `BAAI/bge-m3` cho mọi chunk (lần đầu tải ~2 GB; CPU mất khoảng vài phút cho vài nghìn chunk).
Lưu ở `data/index/`. Dùng chung cho cả 3 pipeline.

**Giải thích**: embedding biến văn bản thành vector sao cho đoạn cùng nghĩa có vector gần nhau. Vector được chuẩn
hoá độ dài 1 nên tích vô hướng = cosine similarity. FAISS `IndexFlatIP` tìm chính xác (không xấp xỉ), đủ nhanh
cho vài chục nghìn chunk. bge-m3 là model đa ngữ, hỗ trợ tiếng Việt tốt và chạy trên máy (không tốn quota).

**Re-ranking** (dùng ở pipeline 2): bi-encoder (embedding) mã hoá câu hỏi và chunk riêng rẽ → nhanh nhưng thô.
Cross-encoder (`bge-reranker-v2-m3`) đọc câu hỏi và chunk cùng lúc → chính xác hơn nhưng chậm, nên chỉ chấm lại
50 ứng viên. Kết quả in ra "vị trí ban đầu" của chunk được giữ — VD `2, 1, 3, 10, 11` nghĩa là re-ranking kéo chunk
hạng 10 và 11 lên top-5. Đây là ví dụ hay cho slide.

---

## 3. Đồ thị tri thức — `build-graph`

**Bước 3a — ước tính trước khi tốn quota:**

```bash
python -m src.cli build-graph --dry-run
```

In số lượt gọi LLM và số token ước tính. So với giới hạn request/ngày, token/ngày của gói API để biết cần mấy ngày.

**Bước 3b — chạy thử 20 đơn vị, đọc kết quả:**

```bash
python -m src.cli build-graph --limit 20
python -m src.cli communities --no-llm
python -m src.cli ask "PhoBERT dựa trên mô hình nào?" --method graph --retrieval-only
```

Mở `data/graph/extractions.jsonl` đọc vài dòng: thực thể có đúng loại không, quan hệ có đúng chiều không, có bị trùng
kiểu "PhoBERT" / "mô hình PhoBERT" không (bước chuẩn hoá phải gộp được). Chưa ổn thì sửa `EXTRACT_PROMPT` trong
`src/graph/extract.py` (và tăng `PROMPT_VERSION` để cache tự trích xuất lại).

**Bước 3c — chạy toàn bộ:**

```bash
python -m src.cli build-graph
python -m src.cli communities
```

Có cache theo từng đơn vị: hết quota / mất mạng / tắt máy giữa chừng thì chạy lại lệnh, nó làm tiếp từ chỗ dừng.
Commit `data/graph/extractions.jsonl` và `data/graph/communities.json` để khỏi chạy lại.

**Giải thích khi bảo vệ:**
- *Schema cố định* (`ENTITY_TYPES`, `RELATION_TYPES` trong `src/config.py`): 9 loại thực thể, 12 loại quan hệ cho
  lĩnh vực NLP. Nhãn tự do làm đồ thị vỡ vụn; nhãn lạ gom về `liên_quan_đến`; nhãn bị động ("được đề xuất bởi")
  đảo chiều về dạng chủ động.
- *Chuẩn hoá tên*: NFC, bỏ tiền tố chung chung ("mô hình PhoBERT" → "PhoBERT"), gộp khác hoa/thường.
- *Đơn vị trích xuất*: gộp các chunk liền nhau tới ~1500 ký tự cho 1 lượt gọi để đỡ tốn lượt, nhưng nguồn của từng
  thực thể/quan hệ vẫn ghi về đúng chunk nhắc tới nó.
- *Output dạng mảng gọn* `[["PhoBERT","METHOD"]]` thay vì object dài → ít token đầu ra (chậm và tốn nhất).
- *Leiden*: chia thực thể thành cụm sao cho cạnh trong cụm dày, giữa cụm thưa (tối đa modularity). Mỗi cụm ≈ một
  chủ đề; LLM tóm tắt từng cụm để trả lời câu hỏi tổng quan.
- *Neo4j (tuỳ chọn)*: `docker compose up -d`, đặt `GRAPH_BACKEND=neo4j`, chạy lại `build-graph` (dùng cache, không tốn
  quota). Mở http://localhost:7474 để chụp hình đồ thị. Hai backend chạy chung một bộ test nên kết quả như nhau.

**Bước 3d — đồ thị đối chứng không dùng LLM và chấm đồ thị bằng nhãn người gán:**

```bash
python -m src.cli build-graph --extractor rules
```

Dựng đồ thị thứ hai bằng luật (`src/graph/rule_extract.py`): nhận thực thể bằng mẫu tên kỹ thuật (CNN, PhoBERT,
F1-score), cụm tiếng Anh viết hoa, họ người Việt, tiền tố tổ chức và từ điển bài toán / khái niệm; nhận quan hệ bằng mẫu
câu ("X dựa trên Y" → `sử_dụng`, "X do Y phát triển" → Y `đề_xuất` X); hai thực thể đứng sát nhau mà không khớp mẫu
nào → `liên_quan_đến`. Kết quả đi qua đúng bước chuẩn hoá / gộp của bản LLM và ghi vào `data/graph_rules/` (kèm chia cụm
Leiden, tóm tắt dự phòng). Chạy vài giây, không tốn quota.

```bash
python -m src.cli kg-sample
python -m src.cli kg-eval
```

`kg-sample` chọn 30 đoạn (mỗi tài liệu một đoạn, bỏ bảng số và danh mục tham khảo) và tạo file trống trong
`data/eval/kg_gold/`. Hai người gán nhãn độc lập theo [HUONG_DAN_GAN_NHAN.md](HUONG_DAN_GAN_NHAN.md) rồi thống nhất vào
`chung/`. `kg-eval` chấm cả hai đồ thị so với `chung/` (precision / recall / F1 cho thực thể và quan hệ), tính độ đồng
thuận giữa hai người gán và số liệu cấu trúc của từng đồ thị → `results/kg_eval/`. `kg-sample` từ chối ghi đè khi đã có
nhãn (trừ khi thêm `--force`).

---

## 4. GraphRAG rút gọn trả lời thế nào (`src/pipelines/graph_rag.py`)

1. **Phân tích câu hỏi** (1 lượt LLM): LOCAL hay GLOBAL + các thực thể được nhắc tới. LLM lỗi → luật từ khoá
   ("tổng quan", "xu hướng", "chủ đề chính" → GLOBAL).
2. **Nối thực thể**: khớp tên/tên gọi khác → tìm theo từ → cosine embedding; thêm cả tên thực thể xuất hiện nguyên
   văn trong câu hỏi.
3. **Lấy đường đi**: đường ngắn nhất giữa các thực thể của câu hỏi (lõi của câu đa bước) + mở rộng 1–2 bước, không
   đi xuyên node quá nhiều cạnh (hub).
4. **Xếp hạng đường đi** — cộng điểm cho: đường nối ≥ 2 thực thể của câu hỏi; đường chạm loại thực thể được hỏi
   ("tổ chức **nào**" → ORG); đường đi qua loại quan hệ mà động từ trong câu hỏi gợi ý ("phát triển" → đề_xuất,
   "dựa trên" → sử_dụng); đường ngắn; cạnh xuất hiện nhiều lần.
5. **Ngữ cảnh** = 15 đường quan hệ viết thành câu + chunk bằng chứng của các cạnh + top-5 chunk vector, bỏ trùng.
6. **Global**: chọn 5 cụm gần câu hỏi nhất → mỗi cụm cho một ý trả lời kèm điểm 0–100 (map, chạy song song) → bỏ ý
   dưới 20 điểm → gộp (reduce). Không cụm nào đạt thì quay về Local.

Ví dụ trên kho mẫu — "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?":
`PhoBERT --(sử dụng)--> RoBERTa; Facebook AI --(đề xuất)--> RoBERTa`. Naive RAG phải may mắn lấy được cả đoạn nói
PhoBERT dựa trên RoBERTa *và* đoạn nói RoBERTa của Facebook AI (ở 2 tài liệu khác nhau); GraphRAG đi thẳng theo cạnh.

**Cần nói rõ trong báo cáo**: GraphRAG Local bổ sung ngữ cảnh ngoài 5 đoạn vector (thêm đường quan hệ và tối đa 5 chunk qua đồ thị) —
đó là bản chất phương pháp, nhưng phải ghi ra.

---

## 5. Bộ câu hỏi đánh giá — `data/eval/questions.json`

Sao chép định dạng từ `data/eval/sample_questions.json`:

```json
{
  "id": "m01",
  "question": "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?",
  "ground_truth": "PhoBERT dựa trên RoBERTa, do Facebook AI công bố.",
  "type": "multi-hop",
  "sources": ["phobert.pdf#2", "roberta.pdf#1"],
  "evidence": ["RoBERTa", "Facebook AI"]
}
```

- `type`: `single-hop` (đáp án nằm ở 1 đoạn), `multi-hop` (phải nối ≥ 2 mẩu thông tin, thường ở 2 tài liệu khác
  nhau), `global` (tổng quan cả kho).
- `sources`: file và trang chứa đáp án (`#trang`, bỏ trống trang nếu không chắc) — để đo "Có ít nhất một nguồn đúng".
- `evidence`: cụm từ phải có trong ngữ cảnh truy hồi — để đo "Có bằng chứng".
- Gợi ý tỉ lệ cho 60 câu: ~25 single-hop, ~25 multi-hop, ~10 global.
- Quy tắc viết: đáp án phải tra được trong tài liệu (ghi trang), câu multi-hop phải thật sự cần 2 bước, các thành
  viên kiểm tra chéo câu của nhau. Lệnh `evaluate` báo lỗi rõ ràng nếu file sai định dạng.

**Bộ chính gồm 130 câu từ 28 tài liệu**, gồm 58 single-hop, 59 multi-hop và 13 global.
Số trang trong `sources` là thứ tự trang trong file PDF (đúng như
`data/processed/pages.jsonl`), không phải số in trên trang. Mọi chuỗi `evidence` đã được đối chiếu là có trong
trang được dẫn. `data/eval/questions_reserve.json` chứa 24 câu single-hop dự phòng (`r001`–`r024`) để thay thế
khi loại câu.

---
## 6. Đánh giá

Kết quả chính ở `results/bo_130/`. Bốn thành viên chấm tay theo hình thức chấm mù trên mẫu 74 câu, có 73 câu đủ điểm. Chủ dự án xác nhận chấm tay, không dùng AI. Xem mục 5.4 của báo cáo. Tác tử AI chấm thử bộ 100 câu cũ để đối chiếu. Các lệnh sau minh họa một lượt chạy riêng, hãy dùng thư mục mới để tránh ghi đè.
## 6. Đánh giá — `evaluate`, chấm tay, `summarize`

```bash
python -m src.cli --results-dir results/thu_nhanh evaluate --retrieval-only --limit 10   # thử nhanh, không tốn quota
python -m src.cli --results-dir results/lan_moi evaluate                               # sinh câu trả lời cho cả bộ câu hỏi
python -m src.cli --results-dir results/lan_moi summarize --ragas                      # chấm RAGAS cho answers.jsonl đã có (tốn quota)
```

Kết quả ở `results/lan_moi/`: `answers.jsonl` (từng câu × từng phương pháp), `summary.md` (bảng dán vào báo cáo),
`manual_grading.csv` (để chấm tay). Có thể chạy `evaluate --ragas` để làm cả hai bước một lần.

Chạy lại một phần mà không ghi đè kết quả chính: `--ids g001,g002` chỉ chạy các câu đó, `--methods graph` chỉ
chạy một phương pháp, đặt `--results-dir` (đứng trước tên lệnh) sang thư mục khác, VD
`python -m src.cli --results-dir results/thu_nghiem evaluate --ids g001,g002 --methods graph --ragas`.

### Chấm tay cho một lượt chạy riêng

```bash
python -m src.cli --results-dir results/lan_moi grade-blind    # tạo results/lan_moi/cham_tay/cham_ABC.csv (để chấm) + khoa_ABC.csv (khoá, đừng mở)
python -m src.cli --results-dir results/lan_moi grade-blind --grader lan --sample 30   # file trống cham_ABC_lan.csv cho người chấm thứ hai
python -m src.cli --results-dir results/lan_moi grade-merge    # chấm xong: đổi A/B/C về tên phương pháp, ghi vào results/lan_moi/manual_grading.csv
python -m src.cli --results-dir results/lan_moi summarize      # bảng tổng hợp có thêm cột "Chấm tay"
```

Trong `cham_ABC.csv`, tên phương pháp được thay bằng A/B/C và thứ tự xáo riêng cho từng câu hỏi, để người chấm không
biết câu nào là GraphRAG. Mỗi câu hỏi có 3 dòng liền nhau, nên chấm cả 3 dòng một lượt cho công bằng.

**Thang điểm**: cột `grade` chỉ ghi `đúng` (= 1), `một phần` (= 0,5) hoặc `sai` (= 0). Điểm của một phương pháp là
trung bình cộng (VD 0,62 = 62 %). Chọn 3 mức vì hai người dễ chấm giống nhau hơn thang 5 hay 10 điểm, và cùng thang 0–1
với RAGAS nên so được. File chấm chỉ có cột `grade`, không có cột ghi chú.

| Mức | Khi nào (so với `ground_truth`) |
|---|---|
| đúng | Có đủ các ý chính của đáp án, không có thông tin sai. Diễn đạt khác, dài hơn hoặc thêm chi tiết đúng vẫn là đúng. |
| một phần | Đúng hướng nhưng thiếu ý quan trọng; multi-hop chỉ đúng một bước; ý chính đúng nhưng kèm một chi tiết phụ sai. |
| sai | Sai ý chính, bịa, lạc đề, hoặc từ chối ("Tôi không tìm thấy…") trong khi tài liệu có đáp án. |

- **Câu global** (đáp án có 3–5 ý): nêu được khoảng 2/3 số ý trở lên là `đúng`, ít nhất 1 ý là `một phần`, không có ý
  nào là `sai`.
- **Câu từ chối**: chấm `sai`, vì câu hỏi nào cũng được sinh từ tài liệu nên đều có đáp án.
- **Câu hỏi hoặc đáp án chuẩn có lỗi**: để trống `grade` cả 3 dòng A/B/C và ghi lại mã câu. Khi rà soát câu hỏi thì
  bỏ câu đó cho cả 3 phương pháp.

**Quy trình**:
1. Cả nhóm chấm chung khoảng 10 dòng để thống nhất cách hiểu.
2. Thêm người chấm: `grade-blind --grader <tên>` tạo `cham_ABC_<tên>.csv` cột `grade` để trống, cùng khoá A/B/C với
   file chính; thêm `--sample 30` để chỉ lấy 30 câu, chia theo tỉ lệ loại câu. Đừng chép `cham_ABC.csv` đã có điểm.
3. Đo độ đồng thuận: hai người chấm độc lập cùng khoảng 30 câu. `grade-merge` tự tính tỉ lệ giống nhau và Cohen's
   kappa (kappa trên 0,6 là khá), và ghi thêm một dòng vào `cham_tay/dong_thuan.csv`, nên kết quả lần đo đầu vẫn còn
   sau khi nhóm sửa file cho khớp. Dòng chấm lệch được ghi vào `cham_tay/lech.csv` và chưa được tính điểm. Nhóm bàn
   xong thì sửa các file cho khớp rồi chạy lại `grade-merge`.
4. Nếu thiếu thời gian, ít nhất chấm toàn bộ câu global và multi-hop cùng khoảng 15 câu single-hop. Luôn chấm đủ
   A/B/C của mỗi câu; `grade-merge` sẽ báo những câu mới chấm dở.

**Lưu ý với Excel**: lưu đúng kiểu file CSV. Nếu Excel lưu với dấu `;`, bảng mã Windows tiếng Việt hoặc ghi `0,5`, lệnh
vẫn đọc được. Ô ghi sai chữ (VD `dugn`) bị bỏ qua và được in thành CẢNH BÁO kèm số dòng, nên đọc kỹ thông báo sau
`grade-merge`. `grade-merge` ghi lại toàn bộ `manual_grading.csv` theo các file A/B/C, vì vậy đừng chấm trực tiếp vào
`manual_grading.csv` nữa.

**Chạy lại pipeline**: điểm chỉ gắn với đúng câu trả lời đã chấm. Nếu `evaluate` sinh câu trả lời khác, điểm cũ của
lượt đó bị bỏ (cần chấm lại), và `answers.jsonl` / `manual_grading.csv` cũ được sao lưu thành `*.cu_<thời điểm>.*`
trước khi ghi đè. Thí nghiệm mới nên chạy vào thư mục riêng: `python -m src.cli --results-dir results/<tên> evaluate …`.

| Chỉ số | Ý nghĩa | Ai chấm |
|---|---|---|
| Có ít nhất một nguồn đúng | ít nhất một tài liệu/trang truy hồi khớp nguồn tham chiếu | tự động |
| Có bằng chứng | tỉ lệ cụm từ `evidence` có trong ngữ cảnh | tự động |
| Faithfulness | các ý trong câu trả lời có được ngữ cảnh ủng hộ (chống bịa) | RAGAS (LLM) |
| Answer relevancy | câu trả lời có đúng trọng tâm câu hỏi | RAGAS (LLM) |
| Context precision | ngữ cảnh liên quan có đứng đầu không | RAGAS (LLM) |
| Context recall | ngữ cảnh có đủ thông tin của đáp án chuẩn không | RAGAS (LLM) |
| Chấm tay | đúng / một phần / sai so với đáp án chuẩn | nhóm |
| Latency | thời gian trả lời trung bình (giây) | tự động |

**Khi thầy hỏi "vì sao cần chấm tay song song RAGAS?"** — RAGAS dùng LLM làm giám khảo, có thể chấm sai với tiếng
Việt; chấm tay một phần để kiểm tra RAGAS có khớp đánh giá của người không (câu hỏi nghiên cứu (ii) của đề tài).

---

## 7. Phân tích lỗi

Đọc `results/answers.jsonl`, lọc các câu GraphRAG sai (hoặc đúng mà Naive RAG sai). Mỗi dòng có `seed_entities`,
`graph_paths`, `contexts`, `search_type` để truy ra lỗi nằm ở bước nào:

| Mã | Lỗi | Dấu hiệu | Hướng sửa |
|---|---|---|---|
| E1 | Nối sai thực thể | `seed_entities` trống / lệch câu hỏi | thêm alias, hạ `ENTITY_LINK_MIN_SIM` |
| E2 | Thiếu cạnh | thực thể đúng nhưng không có đường tới đáp án | LLM trích sót quan hệ, hoặc chunking cắt mất |
| E3 | Thiếu bước | đáp án cách > 2 bước (VD PhoBERT → RDRSegmenter → VnCoreNLP ← Vũ Thanh) | tăng `GRAPH_HOPS` |
| E4 | Nhiễu do hub | `graph_paths` toàn quan hệ chung chung | giảm `MAX_NODE_DEGREE` |
| E5 | Sai Local/Global | câu tổng quan chạy Local hoặc ngược lại | thêm từ khoá `GLOBAL_HINTS` |
| E6 | LLM bỏ qua ngữ cảnh | ngữ cảnh có đáp án nhưng trả lời "không tìm thấy" | sửa `ANSWER_PROMPT`, giảm số đường |

Ví dụ E3 có sẵn trên kho mẫu: câu m02 trong `sample_questions.json`.

---

## 8. Demo

```bash
python -m streamlit run app.py
```

Gọi Streamlit qua `python -m` (trong môi trường `.venv`): Windows có thể chặn file `streamlit.exe`.
Màu, kiểu chữ và việc tắt tự tải lại khi sửa code nằm ở `.streamlit/config.toml`; sửa code xong thì Ctrl+C rồi chạy lại.

- Tab **Hỏi đáp**: gõ câu hỏi hoặc bấm câu hỏi mẫu, chọn 1–3 phương pháp, xem câu trả lời cạnh nhau. Mỗi khung có
  thời gian, nguồn, quan hệ lấy từ đồ thị, hình đồ thị con (thực thể xuất phát viền đậm) và đoạn văn đưa cho LLM.
- Tab **Đồ thị tri thức**: tìm một thực thể để xem các quan hệ quanh nó (1 hoặc 2 bước), hoặc chọn một cụm Leiden
  để đọc tóm tắt và xem hình.
- Tab **Kết quả đánh giá**: bảng chỉ số, biểu đồ theo loại câu hỏi (từ `results/summary.json`) và xem lại từng câu
  hỏi trong `results/answers.jsonl`. Điểm của bộ 100 câu cũ trong `results/manual_grading.csv` là điểm tác tử AI chấm thử. Không gọi API.
- Tab **Hướng dẫn**: giải thích cách dùng và trạng thái hệ thống, kể cả khi Windows chặn PyTorch.

Quay sẵn video demo phòng khi mạng / API lỗi lúc trình bày.

---

## Tham số hay chỉnh (`.env`)

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 512 / 50 | kích thước chunk (ký tự) |
| `TOP_K_NAIVE` | 30 | số đoạn của riêng Naive RAG (đặt 5 để tái lập cấu hình cũ) |
| `TOP_K_FINAL` | 5 | số đoạn sau Re-ranking và số đoạn vector của GraphRAG Local |
| `TOP_K_RETRIEVE` | 50 | số ứng viên cho re-ranking |
| `EXTRACT_UNIT_CHARS` | 1500 | độ dài đoạn mỗi lượt trích xuất |
| `GRAPH_HOPS` | 2 | số bước mở rộng trên đồ thị |
| `MAX_GRAPH_PATHS` / `MAX_GRAPH_CHUNKS` | 15 / 5 | số đường quan hệ / chunk thêm từ đồ thị |
| `GLOBAL_TOP_COMMUNITIES` | 5 | số cụm dùng cho Global search |
| `GRAPH_SEARCH_MODE` | auto | `auto`: LLM chọn Local/Global cho từng câu; `local` / `global`: ép một chế độ (thí nghiệm) |
| `LLM_REQUESTS_PER_MINUTE` | 30 | giãn nhịp gọi LLM theo giới hạn của gói API |

## Đồ thị ngoại tuyến và đánh giá bổ sung

- [Dựng và xem đồ thị ngoại tuyến](KG_OFFLINE.md) và [hướng dẫn tái lập](TAI_LAP.md).
- [Mục 16](MUC16_NGOAI_KHO.md) kiểm tra từ chối trên 18 câu ngoài kho, tách riêng khỏi 130 câu chính.
- [Mục 17](MUC17_TOKEN_F1.md) trình bày Token-F1 và chấm mù lịch sử. Các bảng 100 câu dùng bộ đáp án khác với bộ chính. Naive mặc định lấy 30 đoạn.
