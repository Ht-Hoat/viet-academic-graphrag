# Mục 17 — Token-F1 tiếng Việt và chấm mù ba phương pháp

## Naive RAG mặc định lấy 30 đoạn

Trong lần chấm mù A/B trên 100 câu, cùng prompt, BGE-M3 và gpt-4o-mini (temperature 0,1), kết quả như sau.

| Naive | Đúng / một phần / sai | Điểm AI | Token-F1 | Recall đáp án | Từ chối |
|---|---|---:|---:|---:|---:|
| k=5 (lịch sử) | 23 / 45 / 32 | 0.455 | 0.289 | 0.245 | 20 |
| k=30 (mặc định) | 35 / 49 / 16 | 0.595 | 0.350 | 0.310 | 9 |

Nhóm chọn k trên chính bộ đánh giá. Hai cấu hình sinh đáp án ở hai phiên khác nhau. Chỉ một Claude Sonnet 5.6 chấm, chưa có người chấm kiểm. Điểm k=5 khác đợt ba phương pháp vì chấm lại trong đợt A/B. Chỉ nên đối chiếu điểm AI trong cùng đợt.

So sánh trực tiếp với Re-ranking và GraphRAG thiếu công bằng. Re-ranking giữ 5 đoạn sau khi xét 50 ứng viên. GraphRAG Local lấy 5 đoạn vector và bổ sung bằng chứng đồ thị. Global chọn 5 cụm. Đặt `TOP_K_NAIVE=5` để chạy lại cấu hình cũ mà không đổi các phương pháp khác.

Nguồn trong `results/muc17_token_f1/naive_k30/` gồm `AI_GRADE.md` và `TOKEN_F1.md`.

## Kết quả lịch sử trên 100 câu hỏi (Naive k=5)

| Phương pháp | Điểm AI | Token-F1 | Recall đáp án |
|---|---:|---:|---:|
| RAG + Re-ranking | 0.580 | 0.336 | 0.288 |
| GraphRAG | 0.490 | 0.299 | 0.276 |
| Naive RAG | 0.460 | 0.289 | 0.245 |

Claude Sonnet 5.6 chấm một lượt trên 300 câu trả lời. Chưa có người chấm thứ hai. Câu g011 còn lộ mã đoạn trong tệp chấm nên có thể làm lộ phương pháp. Giữ nguyên điểm đã chấm. Điểm AI là trung bình của đúng (1), một phần (0,5) và sai (0).

Naive RAG và RAG + Re-ranking lấy từ 200 dòng lịch sử trong `results/answers.jsonl`. GraphRAG lấy từ `results/thi_nghiem_graph_rerank/official_graph_shared/answers.jsonl`, phiên `muc17-shared-1cc9cd98` dùng gpt-4o-mini, temperature 0.1, BGE-M3, định tuyến tự động. Có 86 lượt Local, 14 lượt Global và 0 lỗi. Tuyến thực tế khác loại câu do người lập bộ câu hỏi gán. Các phương pháp được sinh ở các phiên khác nhau nên không thể quy toàn bộ chênh lệch cho kiến trúc.

**Phạm vi số liệu.** Cả bảng A/B k=5 và k=30 lẫn bảng ba phương pháp là kết quả lịch sử của bộ 100 câu. Bộ Mục 14 (`e9056fe`) khác bộ 130 câu trên GitHub (`a57bbbf`) ở 14 đáp án chung (g002, g004, g007, m001, m002, m003, m005, m018, m020, m021, m029, s029, s034, s048), câu hỏi g003 và nhãn nguồn của 17 câu. Lượt ba phương pháp đã hiệu chỉnh s029 và s034 trong bộ nhớ. Các tệp lịch sử `summary_300` và `per_row_scores.jsonl` còn dùng GraphRAG cũ. Không dùng các điểm này để kết luận cho bộ 130 câu.

## Cách tính

1. **Chuẩn hoá và tách âm tiết (`tokenize_vi_syllables`)**:
   - Chuẩn hoá Unicode **NFC** (`src.text.nfc`).
   - Chuyển về chữ thường (`.lower()`).
   - Loại bỏ nhãn trích dẫn trong ngoặc vuông bằng `CITATION_RE = re.compile(r"\[(?:\s*(?:C?\d+)\s*(?:[,;\-–]\s*C?\d+\s*)*)\]", re.IGNORECASE)` (ví dụ `[1]`, `[2][3]`, `[1, 2]`, `[1-3]`, `[C12]`).
   - Loại bỏ dấu câu và dấu gạch dưới (`_`), tách theo âm tiết bằng `re.compile(r"[^\W_]+", re.UNICODE)`.
2. **Giao multiset** giữa danh sách âm tiết dự đoán (`pred`) và đáp án chuẩn (`gold`):
   - `overlap = sum((Counter(pred) & Counter(gold)).values())`
   - `P = overlap / len(pred)` (`token_precision`)
   - `R = overlap / len(gold)` (`token_recall` / `answer_recall`)
   - `F1 = 2 * P * R / (P + R)` (`0.0` nếu `overlap == 0`).

Lấy trung bình trên từng câu và làm tròn ba chữ số thập phân. Khi xem nhóm global, chỉ 1/13 câu có nhãn bằng chứng.

## Xuất bảng mới với bộ 130 câu

Chuẩn bị hai tệp kết quả đã sinh trên cùng bộ câu hỏi hiện hành. Tệp thứ nhất chứa cả ba phương pháp, tệp thứ hai chứa GraphRAG với siêu dữ liệu cấu hình chính thức. Lệnh sau chạy ngoại tuyến và kiểm tra mã câu, loại, câu hỏi và đáp án của từng dòng. Nếu lệch chuẩn, cần chuẩn bị kết quả tương ứng trước khi chấm.

```powershell
python -m src.evaluation.muc17 export-comparison --baseline-answers results/lan_moi/answers.jsonl --graph-answers results/graph_moi/answers.jsonl --out results/doi_chieu --blind-out results/cham_moi
```

Chỉ chuyển `results/cham_moi/cham_tay/cham_ABC.csv` cho người chấm. Giữ kín khóa ánh xạ, điền 390 điểm (đúng, một phần hoặc sai) và giữ nguyên các cột khác. Sau khi lưu bảng về đúng chỗ, chạy hai lệnh sau.

```powershell
python -m src.cli --results-dir results/cham_moi grade-merge
python -m src.cli --results-dir results/cham_moi summarize
```

Mỗi đợt chấm cần thư mục mới và khóa riêng. Không dùng lại bảng điểm 300 dòng.
