# Hướng dẫn gán nhãn thực thể – quan hệ để chấm đồ thị tri thức

Mục đích: nhóm tự tạo **bản chuẩn do người gán** cho 30 đoạn văn, rồi dùng nó chấm hai đồ thị — đồ thị dựng bằng LLM
và đồ thị dựng bằng luật — bằng precision / recall / F1. Không dùng LLM ở bước chấm.

## 1. Chọn đoạn văn

Chạy `python -m src.cli kg-export`. Lệnh tạo:
- `data/eval/kg_gold/van_ban_sach/`: văn bản **đã làm sạch** của từng tài liệu (đúng văn bản hai đồ thị đã đọc), chia
  theo trang; `README.md` trong đó là danh sách tài liệu.
- `data/eval/kg_gold/doan_van_tu_chon.md`: khung có sẵn 30 mục `d01` … `d30` — mỗi tài liệu một mục, thêm một mục cho
  hai tài liệu dài nhất (pl09, tt03).

**Quy tắc — thống nhất trước khi chọn, không đổi giữa chừng:**
1. Mở file của tài liệu, **bắt đầu từ trang ghi trong khung** (trang giữa tài liệu), đọc lần lượt về sau và lấy **đoạn
   văn đầu tiên đạt yêu cầu**. Không lướt cả tài liệu để chọn đoạn "hay". Hết tài liệu mà chưa có thì quay về đầu.
   Mục thứ hai của tài liệu dài nhất: lấy đoạn đạt yêu cầu tiếp theo sau đoạn thứ nhất.
2. **Đạt yêu cầu**:
   - tiếng Việt, nội dung chuyên môn (phương pháp, dữ liệu, thực nghiệm, tổng quan nghiên cứu);
   - một đoạn văn trọn vẹn của tác giả: bắt đầu ở đầu câu, kết thúc ở cuối câu, không vượt qua tiêu đề mục;
   - **600–1.200 ký tự** (4–10 câu). Đoạn của tác giả ngắn hơn → ghép đoạn liền sau nếu cùng ý; dài hơn → cắt ở cuối
     một câu, giữ câu nêu tên thực thể chính;
   - mở đầu bằng từ thay thế ("Mô hình này…") → lấy thêm câu ngay trước để biết nó chỉ ai.
3. **Không lấy**: bảng, công thức, danh sách gạch đầu dòng cụt, tóm tắt tiếng Anh, thông tin tác giả / email, đoạn có
   chữ hỏng font ("Số l ợng", "ph ơ pháp").
4. Nhìn PDF để thấy ranh giới đoạn văn, nhưng **chép chữ từ `van_ban_sach/`**, nguyên văn, không sửa chính tả — nếu chép
   từ PDF, chương trình không tìm thấy đoạn trong văn bản mà đồ thị đã đọc. Văn bản sạch xuống dòng ở cuối mỗi câu
   chấm câu, nên một đoạn văn của tác giả có thể nằm trên nhiều dòng — chép hết các dòng đó.
5. Điền `trang:` và dán đoạn vào giữa hai dòng `---` của mục. Không sửa dòng `## dNN` và `nguon:`. Dán xong chạy
   `python -m src.cli kg-check`: lệnh báo đoạn nào không nằm nguyên văn trong văn bản sạch, ghi sai trang, ngoài
   600–1.200 ký tự hoặc có vẻ bắt đầu / kết thúc giữa câu.

**Trường hợp lưng chừng** (đã áp dụng khi chọn bộ đoạn hiện tại, xem `data/eval/kg_gold/nhat_ky_chon_doan.md`):
- Tiêu đề mục dính liền câu đầu đoạn ("2.2.2. Chi tiết cài đặt Đối với mô hình…") → bắt đầu từ câu đầu, bỏ tiêu đề.
- Dòng đầu trang là nửa câu nối từ trang trước → bắt đầu ở câu trọn vẹn đầu tiên phía sau.
- Chú thích hình, chú thích cuối trang hay bảng chen giữa → không ghép qua phần chen giữa.
- Câu cuối kết thúc bằng dấu hai chấm dẫn vào công thức / danh sách → bỏ câu đó.
- Liệt kê "(1) …", "Bước 1: …" mà mỗi ý là câu hoàn chỉnh → coi là văn xuôi; gạch đầu dòng cụt → không.
- Biểu thức ngắn nằm trong câu → được; công thức đứng riêng dòng, ký tự công thức bị vỡ → không.
- Mất dấu cách giữa các từ nhưng đọc được → giữ; mất chữ cái ở mọi trang → bỏ cả tài liệu.
- Chưa đủ 600 ký tự → ghép dòng liền sau nếu cùng chủ đề; đủ 600 → dừng ở cuối dòng đó.
6. **Người chọn đoạn không xem đồ thị hay output của hệ thống.** Tốt nhất người chọn đoạn không tham gia gán nhãn;
   nếu không, chọn xong cả 30 đoạn rồi mới bắt đầu gán.

Ghi quy tắc này vào báo cáo khi trình bày kết quả. Cách khác (máy chọn ngẫu nhiên từng chunk): `kg-sample` — kém hơn
vì chunk cắt theo độ dài, hay đứt giữa câu.

## 2. Quy trình gán nhãn

> **Bản hiện tại (18/11/2026):** `nguoi_1/`, `nguoi_2/` do hai tác tử AI gán độc lập và `chung/` do Claude phân xử —
> **nhóm đã duyệt xong ngày 18/11/2026** (bản chuẩn chính thức). Cách duyệt đã dùng: đọc `chung/can_duyet.csv` (83 chỗ hai tác tử bất đồng, kèm đề xuất giữ / bỏ
> và lý do), sửa `chung/thuc_the.csv` và `chung/quan_he.csv` nếu không đồng ý, rồi ghi vào báo cáo là "AI gán nháp,
> người duyệt". Chi tiết ở `data/eval/kg_gold/nhat_ky_chon_doan.md`. Quy trình gốc cho người gán như dưới đây.

1. Đọc các đoạn trong `data/eval/kg_gold/doan_van_tu_chon.md`. Mỗi đoạn có mã `d01` … `d30`.
2. **Hai người gán độc lập**, mỗi người điền vào thư mục của mình:
   `data/eval/kg_gold/nguoi_1/` và `data/eval/kg_gold/nguoi_2/`, gồm hai file `thuc_the.csv` và `quan_he.csv`.
   - Không xem nhãn của người kia.
   - **Không xem đồ thị hay câu trả lời của hệ thống** (không mở `data/graph*`, không chạy `ask`) — nếu xem, bản chuẩn
     sẽ thiên về hệ thống đó.
3. Hai người họp, so từng đoạn, thống nhất và điền bản cuối vào `data/eval/kg_gold/chung/`. Chỗ nào bất đồng thì
   quay lại mục 3–4 dưới đây để quyết; ghi lại các trường hợp khó vào cuối file này cho lần sau.
4. Chạy `python -m src.cli kg-eval`. Kết quả ở `results/kg_eval/bao_cao.md`: điểm của từng đồ thị so với `chung/`, và
   độ đồng thuận giữa `nguoi_1` và `nguoi_2`.

Ước tính: 3–5 phút mỗi đoạn, khoảng 2 giờ mỗi người.

**Điền file bằng Excel:** mở file `.csv`, giữ nguyên dòng tiêu đề, mỗi thực thể / quan hệ một dòng, lưu lại dạng
CSV UTF-8. Excel lưu bằng dấu phẩy hay dấu chấm phẩy đều đọc được.

| File | Cột |
|---|---|
| `thuc_the.csv` | `doan_id`, `ten`, `loai` |
| `quan_he.csv` | `doan_id`, `nguon`, `quan_he`, `dich` |

## 3. Thực thể

**Gán:** tên riêng hoặc thuật ngữ chuyên môn của lĩnh vực NLP / học máy được nhắc trong đoạn.

- Mỗi thực thể ghi **một lần cho mỗi đoạn**, dù được nhắc nhiều lần.
- Ghi tên **như trong văn bản**, bỏ từ chung đứng trước tên riêng: "mô hình PhoBERT" → `PhoBERT`,
  "bộ dữ liệu UIT-VSFC" → `UIT-VSFC`. Không cần sửa hoa / thường.
- **Chữ bị dính** (PDF mất dấu cách ở cx06, ne06, tt03): các đoạn d02, d12, d28, d30 **đã được tách sẵn** cho dễ đọc
  ("kho ngữliệu" → "kho ngữ liệu"). Văn bản gốc mà đồ thị đọc vẫn dính, nên đồ thị có thể lưu tên dính; khi chấm,
  chương trình so khớp bỏ qua dấu cách nên vẫn khớp. Cứ ghi tên đúng chính tả như đoạn đã tách. Nếu còn sót chữ dính,
  chỉ thêm dấu cách — không sửa chính tả hay đổi từ.
- Tên viết tắt trong ngoặc ngay sau tên đầy đủ (hoặc ngược lại) là **cùng một thực thể**: chỉ ghi tên xuất hiện
  trước. "Support Vector Machine (SVM)" → `Support Vector Machine`.
- Tên bị cắt ở đầu / cuối đoạn: gán nếu vẫn đọc ra tên đầy đủ.

**Không gán:**
- Đại từ và danh từ chung không có tên: "mô hình này", "bài báo", "dữ liệu", "kết quả", "hệ thống".
- Con số, tham số, đơn vị: "10 epoch", "20GB", "86,13%".
- Thông tin thư mục trong danh mục tài liệu tham khảo: tên tạp chí, hội nghị, nhà xuất bản, số trang.
- Tên riêng chỉ là **bối cảnh**, không thuộc lĩnh vực NLP / học máy: nền tảng hay trang web là nơi lấy hoặc đăng dữ
  liệu (YouTube, vnexpress.net, baomoi.com, GitHub), tên người / địa danh dùng làm ví dụ minh hoạ, công ty nhắc
  thoáng qua ("gắn thẻ ảnh tự động của Facebook"). Vẫn gán khi tên đó có vai trò chuyên môn trong câu: tổ chức phát
  triển mô hình ("FastText do Facebook phát triển"), bộ dữ liệu có tên (Baomoi, VietTreebank), công cụ hay thư viện
  được dùng (VnCoreNLP, Huggingface).
- Ký hiệu trong công thức: S1, P(y), x_i.

**Loại thực thể** (ghi đúng mã chữ in hoa ở cột `loai`):

| Mã | Ý nghĩa | Ví dụ |
|---|---|---|
| `PERSON` | người, tác giả | Nguyễn Lê Minh, Devlin |
| `ORG` | trường, viện, công ty, nhóm nghiên cứu | VinAI Research, Trường Đại học Công nghệ |
| `PAPER` | bài báo, công trình được nhắc tên | "Một giải pháp tóm tắt văn bản tiếng Việt tự động" |
| `METHOD` | mô hình, thuật toán, kiến trúc, phương pháp có tên | PhoBERT, CNN, SVM, TF-IDF, LexRank |
| `TOOL` | công cụ, thư viện, phần mềm | VnCoreNLP, underthesea, FAISS |
| `DATASET` | bộ dữ liệu, kho ngữ liệu, benchmark | UIT-VSFC, VLSP 2016, Wikipedia tiếng Việt |
| `METRIC` | độ đo đánh giá | F1-score, ROUGE, BLEU, accuracy |
| `TASK` | bài toán | tách từ, phân loại văn bản, tóm tắt văn bản |
| `CONCEPT` | khái niệm chuyên môn khác | học sâu, nhúng từ, cơ chế chú ý |

Phân vân giữa `METHOD` và `CONCEPT`: có tên riêng (thường viết hoa / viết tắt) → `METHOD`; ý niệm chung
("học sâu", "mạng nơ-ron") → `CONCEPT`.

## 4. Quan hệ

**Chỉ gán khi đoạn văn NÓI RÕ** quan hệ giữa hai thực thể đã có trong `thuc_the.csv` của cùng đoạn. Hai thực thể chỉ
đứng gần nhau mà văn bản không nói chúng liên hệ thế nào → **không gán**.

Cột `nguon` → `quan_he` → `dich` đọc thành một câu: "nguồn *quan hệ* đích".

| `quan_he` | Đọc là | Ví dụ (nguon → dich) |
|---|---|---|
| `là_một` | nguồn là một loại / trường hợp của đích | SVM → học có giám sát |
| `thành_phần_của` | nguồn là thành phần / bộ phận của đích | self-attention → Transformer |
| `sử_dụng` | nguồn sử dụng / dựa trên đích | PhoBERT → RoBERTa |
| `cải_tiến` | nguồn cải tiến / mở rộng đích | LSTM → RNN |
| `đề_xuất` | nguồn (người, tổ chức, bài báo) đề xuất / phát triển đích | VinAI Research → PhoBERT |
| `tác_giả_của` | nguồn là tác giả của đích | Nguyễn Lê Minh → (tên bài báo / luận án) |
| `thuộc_về` | nguồn thuộc / làm việc tại đích | Lê Thanh Hương → Trường Đại học Bách khoa Hà Nội |
| `huấn_luyện_trên` | nguồn được huấn luyện trên dữ liệu đích | XLM-R → CommonCrawl |
| `đánh_giá_trên` | nguồn được đánh giá trên bộ dữ liệu / độ đo đích | PhoBERT → F1-score |
| `giải_quyết` | nguồn được dùng cho bài toán đích | PhoBERT → nhận dạng thực thể |
| `so_sánh_với` | nguồn được so sánh với đích | PhoBERT → BERT |
| `liên_quan_đến` | văn bản có nói quan hệ nhưng không nhãn nào ở trên phù hợp | (hạn chế dùng) |

- Câu bị động thì vẫn ghi theo chiều chủ động: "PhoBERT được VinAI phát triển" → `VinAI | đề_xuất | PhoBERT`.
- Liệt kê: "A sử dụng B, C và D" → ba dòng `A sử_dụng B`, `A sử_dụng C`, `A sử_dụng D`.
- Chủ ngữ là danh từ chung ("chúng tôi", "mô hình này", "các tác giả") → không có thực thể nguồn → không gán quan hệ.
- `so_sánh_với` chỉ ghi một chiều, theo thứ tự xuất hiện trong câu.

## 5. Ví dụ hoàn chỉnh

Đoạn `d00`: *"PhoBERT do VinAI Research phát triển, dựa trên RoBERTa và được dùng cho bài toán nhận dạng thực thể.
Trên bộ dữ liệu VLSP 2016, mô hình này đạt F1 94,7%."*

`thuc_the.csv`

| doan_id | ten | loai |
|---|---|---|
| d00 | PhoBERT | METHOD |
| d00 | VinAI Research | ORG |
| d00 | RoBERTa | METHOD |
| d00 | nhận dạng thực thể | TASK |
| d00 | VLSP 2016 | DATASET |
| d00 | F1 | METRIC |

`quan_he.csv`

| doan_id | nguon | quan_he | dich |
|---|---|---|---|
| d00 | VinAI Research | đề_xuất | PhoBERT |
| d00 | PhoBERT | sử_dụng | RoBERTa |
| d00 | PhoBERT | giải_quyết | nhận dạng thực thể |
| d00 | PhoBERT | đánh_giá_trên | VLSP 2016 |
| d00 | PhoBERT | đánh_giá_trên | F1 |

Câu thứ hai dùng "mô hình này" nhưng rõ ràng chỉ PhoBERT → vẫn gán hai quan hệ `đánh_giá_trên`.

## 6. Cách chấm (để trình bày)

So khớp sau khi chuẩn hoá tên giống lúc dựng đồ thị (không phân biệt hoa / thường, bỏ "mô hình", "phương pháp"…
đứng trước tên riêng). Với mỗi đồ thị, lấy các thực thể / quan hệ mà đồ thị ghi nguồn là đoạn đó, rồi tính:

- **Precision** = số đúng / số hệ thống đưa ra; **Recall** = số đúng / số trong bản chuẩn; **F1** = trung bình điều hoà.
- Thực thể: *tên + loại* (chặt) và *chỉ tên* (bỏ qua loại).
- Quan hệ: *đủ nhãn* (đúng nguồn, quan hệ, đích); *có nhãn rõ* (bỏ cạnh `liên_quan_đến` ở cả hai bên);
  *cặp thực thể* (đúng hai thực thể được nối, bỏ qua nhãn và chiều).
- **Độ đồng thuận** giữa hai người gán: F1 của `nguoi_2` so với `nguoi_1`. Đồng thuận thấp nghĩa là hướng dẫn chưa
  đủ rõ — điểm của hệ thống khi đó cũng kém tin cậy.

## 7. Trường hợp khó đã gặp

(Ghi lại khi họp thống nhất.)
