# Kế hoạch hoàn thiện phần đánh giá và cải thiện GraphRAG

Các việc còn lại sau lần chạy đầy đủ (số liệu ngày 18/11/2026), xếp theo thứ tự nên làm. Mọi lệnh chạy ở thư mục gốc
repo, sau khi bật môi trường ảo (PowerShell: `.venv\Scripts\Activate.ps1`).

| Việc | Ai làm | Thời gian | Gọi API | Code |
|---|---|---|---|---|
| C1. Người chấm thứ hai, đo kappa | 1 người chưa xem file chấm | 2–3 giờ | Không | Có sẵn |
| C2. Rà 100 câu hỏi | 3 người | 3–4 giờ | Không | Không cần |
| C3. Token-F1 và recall đáp án | Claude viết code, nhóm đọc kết quả | ~1 giờ | Không | Cần viết |
| D1. GraphRAG + Re-ranking | 1 người chạy và chấm | ~1,5 giờ chạy, ~2 giờ chấm | ~220 lượt | Cần viết |
| D2. Đổi thứ tự ngữ cảnh để giảm từ chối | 1 người | 15 phút chạy, chấm 18 câu | ~50 lượt | Cần viết (nhỏ) |
| D3. Global search lấy 20 cụm | 1 người | 30 phút chạy, chấm 13 câu | ~290 lượt | Không cần |
| D4. Lọc thực thể chung chung | 1 người | như D1 | ~220 lượt | Cần viết |

Phần C làm cho kết quả hiện có đáng tin hơn và không tốn tiền. Phần D thử cải thiện GraphRAG; mỗi thí nghiệm là một
giả thuyết rút ra từ phân tích lỗi (mục 6 báo cáo), kết quả tốt hay xấu đều đưa vào báo cáo được.

---

## C1. Người chấm thứ hai và độ đồng thuận

**Mục tiêu.** Có số đo cho câu hỏi "chấm tay có ổn định không": hai người chấm độc lập trên cùng 30 câu (90 câu trả
lời), tính tỉ lệ giống nhau và Cohen's kappa.

**Người chấm** là một thành viên chưa mở `cham_ABC.csv` và `khoa_ABC.csv`.

1. Tạo file chấm trống (thay `lan` bằng tên người chấm, không dấu):

   ```powershell
   python -m src.cli grade-blind --grader lan --sample 30
   ```

   Lệnh tạo `results/cham_tay/cham_ABC_lan.csv`: 30 câu (17 single-hop, 9 multi-hop, 4 global), 90 dòng, cột `grade`
   để trống, cùng nhãn A/B/C với file chính. Cùng `--seed` thì luôn ra cùng 30 câu.
2. Gửi cho người chấm file này và bảng thang điểm ở `docs/HUONG_DAN.md` mục 6 (phần "Chấm tay"). Không gửi
   `cham_ABC.csv`, `khoa_ABC.csv`, `manual_grading.csv`.
3. Người chấm mở bằng Excel và điền cột `grade`: `đúng`, `một phần` hoặc `sai`.
   - Chấm 3 dòng A/B/C của một câu liền một lượt.
   - Chỉ so với cột `ground_truth`, không tra thêm tài liệu, không hỏi người khác.
   - Câu trả lời từ chối ("Tôi không tìm thấy…") chấm `sai`.
   - Lưu lại đúng tên file, kiểu CSV. Khoảng 1 phút một dòng.
4. Chép file về `results/cham_tay/` rồi ghép:

   ```powershell
   python -m src.cli grade-merge
   ```

   Đọc dòng `Đồng thuận cham_ABC.csv ↔ cham_ABC_lan.csv: 90 lượt chấm chung, giống nhau …%, Cohen's kappa …`.
   Số này được ghi thêm vào `results/cham_tay/dong_thuan.csv`, nên vẫn còn sau khi sửa file ở bước 5.
   Cách đọc kappa: dưới 0,4 yếu; 0,4–0,6 trung bình; 0,6–0,8 khá; trên 0,8 rất tốt.
5. Xử lý chỗ lệch. Mở `results/cham_tay/lech.csv` (mỗi dòng là một câu trả lời hai người chấm khác nhau). Hai người bàn
   và chốt một mức, rồi sửa cột `grade` ở **cả hai** file cho bằng mức đã chốt. Chạy lại `grade-merge` đến khi báo 0
   lượt lệch, sau đó:

   ```powershell
   python -m src.cli summarize
   ```

   Trong lúc còn lệch, các dòng lệch chưa được tính điểm, nên đừng lấy số từ `summary.md` lúc đó.
6. Nếu kappa dưới 0,6: xem các chỗ lệch có theo một kiểu không (VD một người cho `một phần` khi thiếu một ý, người kia
   cho `đúng`). Viết thêm quy tắc đó vào bảng thang điểm, rồi rà lại `cham_ABC.csv` theo quy tắc mới.
7. Ghi vào báo cáo, mục 5.4 phần "Cách chấm": số câu chấm chéo, tỉ lệ giống nhau, kappa, số chỗ lệch và cách xử lý.
   Nếu điểm sau khi thống nhất thay đổi, cập nhật bảng 5.4 và mục 7 bằng số mới từ `summary.md`.

Có thời gian thì chấm chéo cả 100 câu: bỏ `--sample 30` ở bước 1.

---

## C2. Rà 100 câu hỏi

**Vì sao.** Câu hỏi hoặc đáp án chuẩn sai sẽ làm sai điểm của cả ba phương pháp. Mục 7 báo cáo vẫn ghi "Trả lời sơ bộ
(sẽ cập nhật sau khi rà câu hỏi)".

1. Chia việc: người 1 rà s001–s029, người 2 rà s030–s058, người 3 rà m001–m029 và g001–g013.
2. Với mỗi câu trong `data/eval/questions.json`, mở PDF nguồn theo trường `sources` (dạng `tên_file.pdf#trang`) và
   kiểm tra bốn điểm:
   - Câu hỏi rõ ràng, chỉ có một cách hiểu.
   - `ground_truth` đúng và đủ so với tài liệu.
   - Các cụm trong `evidence` có thật trong trang đó.
   - Loại câu đúng: multi-hop phải cần thông tin từ hai tài liệu; global phải hỏi tổng quan cả kho.
3. Ghi kết quả vào `data/eval/ra_soat_cau_hoi.csv`, các cột `id, nguoi_ra, ket_qua, ghi_chu`, trong đó `ket_qua` là
   `giữ`, `sửa đáp án` hoặc `bỏ`.
4. Rà trước 15 câu mà cả ba phương pháp đều sai: g002, g003, m006, m010, m012, m013, m014, m016, m026, s001, s007,
   s017, s042, s055, s057. Câu sai ở cả ba phương pháp thường là câu có vấn đề.
5. Xử lý:
   - **Sửa đáp án:** sửa `ground_truth` trong `questions.json`, rồi chấm lại 3 dòng A/B/C của câu đó trong mọi file
     `cham_*.csv` theo đáp án mới. Chạy `grade-merge` và `summarize`.
   - **Bỏ câu:** để trống `grade` cả 3 dòng A/B/C trong mọi file `cham_*.csv`, chạy `grade-merge` và `summarize`. Ghi
     mã câu bị bỏ vào báo cáo. Điểm RAGAS và điểm truy hồi vẫn tính trên 100 câu; chạy lại RAGAS tốn API nên chỉ cần
     ghi rõ điều này.
6. Rà xong thì sửa báo cáo:
   - Mục 3.2 thêm một câu: nhóm rà 100 câu theo bốn tiêu chí, sửa x đáp án, bỏ y câu.
   - Mục 7 đổi "Trả lời sơ bộ (sẽ cập nhật sau khi rà câu hỏi)" thành "Trả lời ba câu hỏi nghiên cứu".

---

## C3. Độ đo tự động không cần LLM

- **EM** (khớp nguyên văn) không dùng được ở đây: câu trả lời luôn dài hơn đáp án, nên EM gần như luôn bằng 0.
- **Token-F1:** đưa về chữ thường, bỏ dấu câu và số trích dẫn `[1]`, tách theo âm tiết. Đếm số âm tiết chung giữa câu
  trả lời và đáp án: P = chung / số âm tiết câu trả lời, R = chung / số âm tiết đáp án, F1 = 2PR / (P + R).
- **Recall đáp án:** chính là R ở trên. Độ đo này hợp hơn F1 khi câu trả lời được phép dài.
- **Cách làm:** thêm hàm vào `src/evaluation/metrics.py` và tính trong `summarize`, thêm hai cột vào `summary.md`.
  Không gọi LLM. Sau đó tính tương quan Spearman với chấm tay như đã làm với RAGAS ở mục 5.4, để xem độ đo tự động
  nào gần với người chấm nhất.
- Phần code này Claude viết được trong khoảng một giờ.

---

## D. Thí nghiệm cải thiện GraphRAG

### Quy tắc chung

- **Luôn chạy vào thư mục kết quả riêng**, đặt `--results-dir` TRƯỚC tên lệnh:

  ```powershell
  python -m src.cli --results-dir results/thi_nghiem_graph_rerank evaluate --methods graph_rerank
  ```

  Đừng chạy `evaluate` thẳng vào `results/`: lệnh ghi đè `answers.jsonl` và `manual_grading.csv` của lần chạy chính.
  Bây giờ lệnh đã tự sao lưu bản cũ thành `*.cu_<thời điểm>.*`, nhưng vẫn nên tránh.
- Mọi lệnh khác (`grade-blind`, `grade-merge`, `summarize`) cũng thêm `--results-dir` giống hệt để làm việc trong thư
  mục thí nghiệm.
- Sửa code xong thì chạy `python -m pytest -q` trước khi chạy thí nghiệm.
- **Chấm:** trong thư mục thí nghiệm, chạy `grade-blind`, chấm theo đúng thang điểm, rồi `grade-merge` và `summarize`.
  Thư mục chỉ có một phương pháp nên người chấm biết đang chấm bản mới. Để giảm thiên vị, nhờ người chưa xem kết quả
  cũ chấm, và bám sát bảng thang điểm.
- **So sánh:** so với GraphRAG gốc theo từng câu, trên cùng các câu hỏi, bằng kiểm định hoán vị cặp và khoảng tin cậy
  bootstrap như mục 5.4. Lệnh so sánh hai lần chạy cần viết thêm cùng code thí nghiệm.
- Bỏ `--ragas` nếu muốn tiết kiệm: RAGAS tốn nhiều lượt gọi hơn cả bước trả lời. Các độ đo truy hồi (đúng nguồn, có
  bằng chứng) và chấm tay vẫn có đủ.
- Câu trả lời sinh ở temperature 0,1 nên mỗi lần chạy khác nhau một chút. Chênh lệch nhỏ hơn khoảng 0,03 khó phân biệt
  với dao động ngẫu nhiên.

### D1. GraphRAG + Re-ranking (nên làm đầu tiên)

- **Giả thuyết.** GraphRAG thường lấy được đúng nguồn nhưng ngữ cảnh quá nhiễu. Trong 77 câu GraphRAG trả lời chưa
  đúng hoàn toàn, 59 câu đã có đúng nguồn. Ngữ cảnh Local trung bình có 24 mục (tối đa 15 đường quan hệ và 10 trích
  đoạn), khoảng 5.700 ký tự, gấp 2,7 lần Naive. Dùng cross-encoder lọc còn 5 trích đoạn tốt nhất sẽ bớt nhiễu, và
  bằng số trích đoạn của Naive và Re-ranking nên so sánh công bằng hơn.
- **Code cần viết:**
  - `src/pipelines/graph_rerank.py`: lớp `GraphRerankRAG` kế thừa `GraphRAG`, viết lại `retrieve()`. Lấy 50 ứng viên
    từ vector search (`TOP_K_RETRIEVE`) cộng các trích đoạn đi qua đồ thị, cho `bge-reranker-v2-m3` chấm, giữ 5
    (`TOP_K_FINAL`). Đường quan hệ cũng cho reranker chấm và giữ 5 đường tốt nhất.
  - `src/config.py`: thêm `"graph_rerank": "GraphRAG + Re-ranking"` vào `METHODS`. `src/pipelines/factory.py`: lắp
    pipeline mới, dùng chung reranker với `rerank`.
  - Global search giữ nguyên, vì re-ranking chỉ áp dụng cho Local.
  - Test trên kho mẫu: chạy được, không quá 5 trích đoạn.
- **Chạy** (khoảng 75 phút, vì reranker trên CPU mất ~43 giây một câu):

  ```powershell
  python -m src.cli --results-dir results/thi_nghiem_graph_rerank evaluate --methods graph_rerank
  ```

- **Đọc kết quả.** So điểm chấm tay với GraphRAG gốc (0,435) và Re-ranking (0,570), và so số câu từ chối (18 và 9).
  - Nếu lên gần Re-ranking: nhiễu ngữ cảnh là nguyên nhân chính.
  - Nếu không đổi: vấn đề nằm ở chất lượng đồ thị (mục 5.6), không phải ở lượng ngữ cảnh.

  Cả hai kết luận đều trả lời câu hỏi nghiên cứu (i).

### D2. Đặt trích đoạn trước đường quan hệ

- **Giả thuyết.** GraphRAG từ chối 18 câu, trong đó 12 câu đã có đúng nguồn: s001, s007, s017, s020, s022, s024, m013,
  m014, m015, m021, m026, g003. Ngữ cảnh hiện đặt 15 đường quan hệ lên trước, nên LLM đọc các đường quan hệ không trả
  lời được câu hỏi rồi kết luận "không tìm thấy".
- **Code cần viết:** trong `build_context` (`src/pipelines/base.py`) thêm tuỳ chọn đặt trích đoạn trước, chỉ bật cho
  GraphRAG qua biến `.env` (VD `GRAPH_CONTEXT_ORDER=chunks_first`). Naive và Re-ranking không có đường quan hệ nên
  không bị ảnh hưởng.
- **Chạy thử trên 18 câu từ chối trước** (khoảng 50 lượt gọi):

  ```powershell
  $env:GRAPH_CONTEXT_ORDER = "chunks_first"
  python -m src.cli --results-dir results/thi_nghiem_thu_tu evaluate --methods graph --ids s001,s007,s017,s020,s022,s024,s043,s049,m013,m014,m015,m016,m021,m023,m026,g001,g003,g010
  ```

- **Đọc kết quả.** Đếm còn bao nhiêu câu từ chối, chấm tay 18 câu. Nếu giảm rõ rệt, chạy cả 100 câu để chắc việc đổi
  thứ tự không làm hỏng những câu đang đúng.

### D3. Global search lấy nhiều cụm hơn (không cần sửa code)

- **Giả thuyết.** Global search chỉ map trên 5 cụm chọn theo cosine, nên bỏ sót thông tin. Khi ép mọi câu global chạy
  Global (mục 5.5), Context Recall giảm từ 0,539 xuống 0,099–0,183. Kho có 225 cụm, chỉ một cấp. Map hết 225 cụm thì
  mỗi câu tốn hơn 225 lượt gọi, quá đắt, nên thử 20 cụm.
- **Chạy** 13 câu global (khoảng 290 lượt gọi chưa tính RAGAS):

  ```powershell
  $env:GLOBAL_TOP_COMMUNITIES = "20"
  $env:GRAPH_SEARCH_MODE = "global"
  python -m src.cli --results-dir results/thi_nghiem_global_20 evaluate --methods graph --ragas --ids g001,g002,g003,g004,g005,g006,g007,g008,g009,g010,g011,g012,g013
  ```

  Chạy xong, đóng PowerShell hoặc xoá hai biến (`Remove-Item Env:GLOBAL_TOP_COMMUNITIES, Env:GRAPH_SEARCH_MODE`), để
  lần chạy sau không bị ép Global.
- **So sánh** với `results/global_rerun/forced` (cùng chế độ ép Global, 5 cụm): Context Recall, Answer Relevancy và
  chấm tay 13 câu. Có thể thử thêm 10 cụm để thấy xu hướng.
- **Việc thêm, cần code:** bỏ các cụm sinh ra từ danh mục tài liệu tham khảo (VD cụm "Chinese FrameNet", "Tesnière"
  của tq01 và tt03), trước khi chọn cụm.

### D4. Lọc thực thể chung chung

- **Giả thuyết.** Theo mục 5.6, nhiều thực thể trong đồ thị là danh từ chung ("đối tượng", "khái niệm", "tiếng Việt"). Khi
  câu hỏi nhắc tới chúng, GraphRAG lấy chúng làm điểm xuất phát và kéo về nhiều đường quan hệ vô ích.
- **Code cần viết:** danh sách thực thể chung chung (lấy từ `results/kg_eval/loi_tung_doan.csv`, các dòng `thực thể` /
  `thừa` của đồ thị LLM, cộng các thực thể có bậc rất cao), dùng để loại khỏi `seed_entities` trong `EntityLinker.link`
  (`src/pipelines/graph_rag.py`). Không phải dựng lại đồ thị.
- **Chạy** như D1, thư mục `results/thi_nghiem_loc_thuc_the`, `--methods graph`.
- Có thể kết hợp với D1 nếu cả hai cùng có ích.

### Ghi vào báo cáo

Thêm mục 5.7 "Thí nghiệm cải tiến GraphRAG". Mỗi thí nghiệm ghi:
- giả thuyết và thay đổi (một câu mỗi thứ);
- bảng so sánh với GraphRAG gốc: chấm tay, số câu từ chối, đúng nguồn, độ trễ;
- chênh lệch, p-value và khoảng tin cậy;
- kết luận một câu.

Sau đó cập nhật mục 7: câu (i) có cải thiện hay không, và hướng phát triển nào đã thử.
