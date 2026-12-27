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

Cả ba phương pháp dùng đáp án hiện tại trong `data/eval/questions.json`. Riêng s029 cập nhật tỷ lệ nhãn theo Hình 3 và số đếm, s034 tách điểm NB và NN. Chỉ chuẩn hóa trong bộ nhớ. `summary_300` và `per_row_scores.jsonl` giữ nguyên đợt lịch sử, gồm cả GraphRAG cũ.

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

## Tái tạo bảng điểm AI của lượt trước (offline)

Bản gốc Claude Sonnet 5.6 đã chấm nằm tại `results/muc17_token_f1/for_graders/cham_ABC_cham_AI.csv`. Bảng hiện tại dùng điểm đã ghép của lượt này, khi g011 vẫn còn mã đoạn. Chạy tại thư mục gốc dự án với các tệp kết quả đã lưu. Lệnh không gọi API, không chạy RAGAS và không tạo lại thứ tự chấm.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.muc17 export-comparison --ai-grades results/muc17_token_f1/blind_3way/manual_grading.csv
```

Bảng tổng hợp và từng nhóm nằm trong `results/muc17_token_f1/comparison_three.md` và `comparison_three.json`.

## Chấm mù 300 dòng trên bản sạch

Chỉ chuyển `results/muc17_token_f1/for_graders_clean/cham_ABC.csv` cho người chấm. Bản sạch đã bỏ cả mã đoạn trong ngoặc tròn ở g011 và chưa được chấm lại. Mỗi câu có ba nhãn A/B/C xáo độc lập. Giữ nguyên các cột khác, điền `grade` bằng `đúng`, `một phần` hoặc `sai`. Ghi rõ người chấm hoặc tác tử AI. Không gửi thư mục nội bộ, khóa ánh xạ hay bảng kết quả cho người chấm.

Sau khi nhận đủ 300 điểm trên bản sạch, người quản lý lưu tệp trả về tại `results/muc17_token_f1/blind_3way_clean/cham_tay/cham_ABC.csv` rồi chạy hai lệnh dưới đây từ thư mục gốc dự án. Giữ nguyên thư mục `blind_3way` của lượt AI trước.

```powershell
.\.venv\Scripts\python.exe -m src.cli --results-dir results/muc17_token_f1/blind_3way_clean grade-merge
.\.venv\Scripts\python.exe -m src.cli --results-dir results/muc17_token_f1/blind_3way_clean summarize
```

Nếu cần tạo một đợt độc lập, bỏ đối số `--ai-grades`, chỉ định `--out` riêng và thêm `--blind-out` với đường dẫn thư mục mới vào lệnh `export-comparison`. Mỗi đợt có khóa riêng. Không dùng khóa của đợt khác.
