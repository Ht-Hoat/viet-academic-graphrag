# Báo cáo: Naive RAG, RAG + Re-ranking và GraphRAG rút gọn trên tài liệu học thuật NLP tiếng Việt

> **Trạng thái (27/12/2026).** Bộ câu hỏi 130 câu. Kết luận dựa trên điểm chấm mù của 4 thành viên trong nhóm (mục 5.4). Chủ dự án xác nhận chấm tay, không dùng AI.
> Phần việc có AI hỗ trợ được nêu ở mục 8.

## 1. Mở đầu
- Lý do chọn đề tài: LLM bịa thông tin, tri thức đóng băng; RAG khắc phục; Naive RAG yếu với câu đa bước.
- Ba câu hỏi nghiên cứu: (i) GraphRAG cải thiện bao nhiêu, nhất là câu đa bước; (ii) độ đo nào phản ánh trung thực
  chất lượng; (iii) đánh đổi chất lượng – độ phức tạp – thời gian.
- Phạm vi: tài liệu học thuật tiếng Việt lĩnh vực xử lý ngôn ngữ tự nhiên; dùng model có sẵn, không fine-tune.

## 2. Tổng quan
- RAG (Lewis và cộng sự, 2020); re-ranking bằng cross-encoder (Nogueira và Cho, 2019); GraphRAG (Edge và cộng sự,
  2024); thuật toán chia cụm Leiden (Traag và cộng sự, 2019); bộ đánh giá RAGAS (Es và cộng sự, 2024).
- Mô hình cho tiếng Việt: PhoBERT (Nguyen và Nguyen, 2020), ViT5 (Phan và cộng sự, 2022), BARTpho (Tran và cộng sự,
  2022); embedding đa ngữ bge-m3 (Chen và cộng sự, 2024).

## 3. Dữ liệu

### 3.1. Kho tài liệu
Thu thập 34 file PDF công khai (bài báo, tóm tắt luận án, đề án), danh sách và nguồn ở `data/sources.csv`.
Thống kê từ `data/processed/corpus_report.json`:

| Chỉ số | Giá trị |
|---|---|
| Tài liệu thu thập / dùng / loại | 34 / 28 / 6 |
| Lý do loại | 5 bài báo viết bằng tiếng Anh (`low_vietnamese`: chỉ 0–1,9% chữ cái có dấu tiếng Việt, trong khi 28 tài liệu được giữ đều ≥ 15%), 1 file scan không có lớp chữ (`no_text`) |
| Số trang (tổng / giữ lại) | 453 / 438 |
| Số ký tự sau làm sạch | 977.704 |
| Số chunk (512 ký tự, chồng 50) | 2.723 |

Chủ đề con của 28 tài liệu được dùng: phân loại văn bản 5, cảm xúc – quan điểm 5, nhận dạng thực thể – trích xuất 4,
tóm tắt văn bản 4, hỏi đáp – chatbot 3, tin giả – tương đồng văn bản 3, tách từ – từ loại – cú pháp 2, tổng quan 1,
kho ngữ liệu 1. Theo loại: 23 bài báo, 4 tóm tắt luận án tiến sĩ, 1 đề án thạc sĩ.

**Quy trình làm sạch.** Lệnh `python -m src.cli prepare` (mã ở `src/data/loader.py` và `src/data/chunker.py`) chạy
các bước trong Hình 1. Dòng chữ xanh trong mỗi bước là số liệu đếm lại trên 28 tài liệu được dùng.

![Hình 1. Quy trình chuẩn bị dữ liệu](hinh/quy_trinh_lam_sach.png)

*Hình 1. Quy trình chuẩn bị dữ liệu. Bản vector: `docs/hinh/quy_trinh_lam_sach.svg`.*

**Ví dụ trước / sau làm sạch** — tg03 (Tổng quan phát hiện tin giả tiếng Việt, 2022), trang 2. Văn bản PyMuPDF
trích ra, 9 dòng đầu:

```text
72
Võ Trung Hùng, Ninh Khánh Chi, Trần Anh Kiệt

tin tức thật. Ví dụ: Các lý thuyết ngụ ý rằng tin tức giả mạo
có khả năng khác với sự thật ở một số điểm như phong cách
viết hoặc số liệu thống kê [7] và cách biểu đạt tình cảm [8].
Hiện nay, một số nhà khoa học đã đề xuất ứng dụng các
mô hình mạng nơ-ron và học sâu (Deep Learning) cho việc
phát hiện tin giả và đã thu được một số kết quả [9], [10].
```

Sau làm sạch: số trang "72" và dòng tên tác giả lặp ở đầu trang bị bỏ (bước ②); các dòng bị ngắt giữa câu được nối
lại, và chỗ nào dòng kết thúc bằng dấu câu thì ngắt đoạn (bước ③):

> tin tức thật. Ví dụ: Các lý thuyết ngụ ý rằng tin tức giả mạo có khả năng khác với sự thật ở một số điểm như phong
> cách viết hoặc số liệu thống kê [7] và cách biểu đạt tình cảm [8].
>
> Hiện nay, một số nhà khoa học đã đề xuất ứng dụng các mô hình mạng nơ-ron và học sâu (Deep Learning) cho việc phát
> hiện tin giả và đã thu được một số kết quả [9], [10].

Những gì làm sạch chưa xử lý được:
- **Header dài 2 dòng che mất số trang.** Bước ② chỉ xét 2 dòng đầu và 2 dòng cuối trang. Khi header tạp chí chiếm
  đủ 2 dòng, số trang hoặc dòng thứ ba bị sót. Ví dụ tm02 trang 2 còn "126" ở đầu đoạn đầu tiên; 37/438 trang (4 bài
  của tạp chí TNU) còn dòng "http://jst.tnu.edu.vn … Email: jst@tnu.edu.vn".
- **Bảng bị dàn phẳng** thành một dòng chữ, mất cấu trúc hàng – cột (xem Ca 5, mục 6).

### 3.2. Bộ câu hỏi đánh giá
`data/eval/questions.json` có 130 câu, chia ba loại:

| Loại câu | Số câu | Có nguồn (tài liệu + trang) | Có cụm từ bằng chứng |
|---|---|---|---|
| single-hop: đáp án nằm trong một tài liệu | 58 | 58 | 58 |
| multi-hop: phải nối thông tin từ hai tài liệu trở lên | 59 | 59 | 59 |
| global: hỏi về cả kho | 13 | 8 | 1 |
| **Tổng** | **130** | **125** | **118** |

Bộ câu hỏi được làm qua hai đợt:
- **Đợt 1:** 100 câu (58 single-hop, 29 multi-hop, 13 global). Khi rà lại với PDF gốc, 77 câu đạt và 23 câu phải sửa.
  Trong 23 câu đó, 14 câu đổi nội dung: 13 câu đổi đáp án chuẩn và g003 đổi câu hỏi. Các câu còn lại chỉ sửa nguồn
  hoặc bằng chứng. Từng quyết định ghi ở `data/eval/ra_soat_cau_hoi.csv`.
- **Đợt 2:** thêm 30 câu multi-hop (m030–m059). Loại câu này là nơi GraphRAG được kỳ vọng mạnh nhất, mà 29 câu ở đợt 1
  quá ít để kết luận.

24 câu dự phòng ở `data/eval/questions_reserve.json`.

## 4. Phương pháp

Cả ba phương pháp đều theo khuôn mẫu RAG (Retrieval-Augmented Generation, Lewis và cộng sự, 2020). Nếu để LLM trả
lời chỉ bằng tri thức đã học trong tham số, mô hình dễ bịa và không biết các tài liệu mới. RAG khắc phục bằng cách
**truy hồi** các đoạn văn liên quan trong kho tài liệu, đưa chúng vào prompt, rồi để LLM **sinh** câu trả lời dựa
trên các đoạn đó. Mỗi hệ thống có hai luồng:
- **Offline (lập chỉ mục, chạy một lần):** làm sạch PDF → chia đoạn → tạo embedding → lưu chỉ mục vector. Riêng
  GraphRAG còn dựng đồ thị tri thức, chia cụm và tóm tắt từng cụm.
- **Online (mỗi câu hỏi):** lấy ngữ cảnh → ghép prompt → LLM sinh câu trả lời kèm trích dẫn.

Ba pipeline dùng chung chunk, mô hình embedding, chỉ mục vector, LLM (gpt-4o-mini; OpenAI, 2024)
và prompt trả lời cho truy hồi đoạn văn. Naive RAG và RAG + Re-ranking cùng đưa đúng 5 đoạn cho LLM. So sánh chính không cùng ngân sách ngữ cảnh vì GraphRAG Local còn thêm đoạn và quan hệ. Prompt chung yêu cầu LLM chỉ dùng thông tin trong ngữ cảnh, ghi số trích đoạn sau mỗi ý ([1], [2][3]), và khi
ngữ cảnh không đủ thì trả lời đúng một câu cố định "Tôi không tìm thấy thông tin liên quan trong tài liệu." (câu "từ
chối" đếm ở mục 5.2).

### 4.1. Naive RAG

Naive RAG là dạng RAG cơ bản nhất: một lượt tìm kiếm vector, lấy k đoạn gần câu hỏi nhất, không xử lý gì thêm. Đề
tài dùng nó làm mốc so sánh (baseline).

**Chia đoạn (chunking).** Văn bản từng trang được chia thành các đoạn (chunk) tối đa 512 ký tự, hai đoạn liền nhau
chồng lấn 50 ký tự. Văn bản được cắt đệ quy, ưu tiên ranh giới thô nhất còn dùng được (đoạn văn → dòng → câu → mệnh
đề → từ), chỉ cắt cứng khi không còn ranh giới nào. Phần chồng lấn giúp một câu nằm vắt qua ranh giới vẫn xuất hiện
trọn vẹn trong ít nhất một chunk. Mỗi chunk thuộc đúng một trang nên câu trả lời trích dẫn được số trang. Kích thước
chunk là một đánh đổi: chunk nhỏ thì vector thể hiện rõ một ý nhưng thiếu ngữ cảnh xung quanh; chunk lớn thì đủ ý
nhưng một vector phải đại diện cho nhiều ý cùng lúc.

**Biểu diễn vector (embedding).** Mô hình bge-m3 (Chen và cộng sự, 2024), một mô hình đa ngữ có hỗ trợ tiếng Việt,
biến mỗi chunk thành một vector 1024 chiều, chuẩn hoá về độ dài 1. bge-m3 là một **bi-encoder**: câu hỏi và đoạn văn
được mã hoá **riêng rẽ** bởi cùng một mạng Transformer. Nhờ vậy vector của 2.723 chunk chỉ cần tính một lần lúc lập
chỉ mục (37 phút trên CPU, mục 5.1); mỗi câu hỏi chỉ phải mã hoá thêm chính câu hỏi.

**Tìm kiếm.** Câu hỏi q được mã hoá thành vector e(q). Độ liên quan giữa q và chunk d là độ tương đồng cosine giữa
hai vector; vì các vector đã chuẩn hoá về độ dài 1, cosine bằng tích vô hướng:

s(q, d) = cos(e(q), e(d)) = e(q) · e(d) / (‖e(q)‖ · ‖e(d)‖) = e(q) · e(d)

Chỉ mục FAISS (Johnson và cộng sự, 2019) loại `IndexFlatIP` tính tích vô hướng giữa e(q) và mọi chunk rồi trả về
k = 5 chunk có điểm cao nhất. Đây là tìm kiếm chính xác, không xấp xỉ; với vài nghìn vector, duyệt toàn bộ vẫn mất
chưa tới một giây. Năm chunk được ghép vào prompt theo thứ tự điểm, mỗi chunk kèm nhãn nguồn "tên file — trang".

**Điểm mạnh và hạn chế.** Naive RAG đơn giản và nhanh (trung bình 2,0 giây mỗi câu, phần lớn là thời gian gọi LLM).
Hạn chế:
- Vector của đoạn văn được tính độc lập với câu hỏi, nên mô hình không đối chiếu được từng chi tiết của câu hỏi với
  từng chi tiết trong đoạn. Một đoạn "cùng chủ đề" có thể xếp trên đoạn thật sự chứa đáp án.
- Mỗi chunk được tìm độc lập. Câu hỏi đa bước cần thông tin ở hai tài liệu khác nhau chỉ trả lời được khi cả hai
  đoạn cùng lọt vào top-5. Ví dụ "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?" cần một đoạn nói PhoBERT dựa
  trên RoBERTa và một đoạn nói RoBERTa do Facebook AI phát triển.
- Câu hỏi tổng quan về cả kho (các chủ đề chính, xu hướng nghiên cứu) không thể trả lời đầy đủ từ 5 đoạn văn rời rạc.

### 4.2. RAG + Re-ranking

**Ý tưởng.** Truy hồi hai tầng (retrieve-then-rerank, Nogueira và Cho, 2019). Tầng 1 dùng bi-encoder lấy **rộng**
nhiều ứng viên với chi phí thấp, mục tiêu là không bỏ sót đoạn liên quan (recall cao). Tầng 2 dùng một mô hình chính
xác hơn nhưng tốn kém hơn để chấm lại các ứng viên, chỉ giữ vài đoạn tốt nhất (precision cao).

**Cross-encoder.** Mô hình chấm lại là bge-reranker-v2-m3 (BAAI, 2024), một cross-encoder đa ngữ xây trên nền bge-m3.
Khác biệt với bi-encoder nằm ở cách đưa câu hỏi và đoạn văn vào mô hình:
- Bi-encoder: s(q, d) = e(q) · e(d). Hai vector được tính riêng rồi mới so sánh.
- Cross-encoder: s(q, d) = g([CLS] q [SEP] d [SEP]). Câu hỏi và đoạn văn được ghép thành **một** chuỗi đưa qua
  Transformer. Nhờ cơ chế self-attention, mỗi từ của câu hỏi được đối chiếu trực tiếp với mỗi từ của đoạn văn; đầu
  ra là một điểm liên quan duy nhất.

Cross-encoder đánh giá chính xác hơn nhưng không tính trước được: mỗi cặp (câu hỏi, đoạn văn) phải chạy cả mô hình
một lần. Vì vậy nó chỉ dùng trên vài chục ứng viên mà tầng 1 đã lọc, không thể chạy trên toàn bộ 2.723 chunk.

**Các bước.**
1. FAISS lấy 50 chunk có cosine cao nhất, dùng cùng chỉ mục với Naive RAG.
2. Cross-encoder chấm 50 cặp (câu hỏi, chunk); mỗi cặp được cắt tối đa 512 token.
3. Sắp xếp lại theo điểm mới và giữ 5 chunk điểm cao nhất, bằng số chunk của Naive RAG để so sánh công bằng. Hai
   chunk bằng điểm thì giữ thứ tự của vector search.
4. Sinh câu trả lời bằng prompt chung.

**Điểm mạnh và hạn chế.** Phương pháp không cần dựng thêm dữ liệu hay huấn luyện gì, và khắc phục trực tiếp hạn chế
thứ nhất của Naive RAG. Cái giá là thời gian: chấm 50 cặp bằng cross-encoder trên CPU mất trung bình 43 giây mỗi câu
(mục 5.2). Re-ranking chỉ **sắp xếp lại** những gì tầng 1 tìm được: đoạn chứa đáp án không nằm trong top-50 thì
không cứu được. Hai hạn chế còn lại của Naive RAG (câu đa bước, câu tổng quan) vẫn còn nguyên.

### 4.3. GraphRAG rút gọn

**Ý tưởng.** GraphRAG (Edge và cộng sự, 2024) bổ sung cho kho đoạn văn một **đồ thị tri thức**. Mỗi nút là một
thực thể (mô hình, bộ dữ liệu, người, tổ chức…), mỗi cạnh là một quan hệ có nhãn và có hướng giữa hai thực thể, và
mỗi cạnh trỏ về các đoạn văn làm bằng chứng. Đồ thị nhắm vào hai hạn chế mà re-ranking không giải quyết được:
- **Câu đa bước** trở thành bài toán tìm đường trên đồ thị, ví dụ PhoBERT → (sử dụng) → RoBERTa ← (đề xuất) ←
  Facebook AI, thay vì trông chờ vector search gặp được cả hai đoạn văn.
- **Câu tổng quan:** đồ thị được chia thành các cụm chủ đề và mỗi cụm được tóm tắt trước, nên có thể trả lời câu hỏi
  về cả kho bằng cách tổng hợp các bản tóm tắt.

Đề tài tự cài đặt lại các bước chính của Edge và cộng sự (2024) cho tài liệu tiếng Việt: phần dựng đồ thị (offline,
bước a–d) và hai chế độ tìm kiếm Local / Global (online, bước e–g).

**a) Trích xuất thực thể và quan hệ bằng LLM.** Các chunk liền nhau được gộp thành đơn vị tối đa 1.500 ký tự (843
đơn vị, mỗi đơn vị một lượt gọi LLM). Prompt yêu cầu LLM trả về JSON gồm thực thể và quan hệ theo một **schema cố
định**: 9 loại thực thể (PERSON, ORG, PAPER, METHOD, TOOL, DATASET, METRIC, TASK, CONCEPT) và 12 loại quan hệ có
hướng (là_một, thành_phần_của, sử_dụng, cải_tiến, đề_xuất, tác_giả_của, thuộc_về, huấn_luyện_trên, đánh_giá_trên,
giải_quyết, so_sánh_với, liên_quan_đến). Prompt kèm một ví dụ mẫu, chỉ cho lấy thông tin có trong đoạn văn, tối đa
15 thực thể và 20 quan hệ mỗi đơn vị. Schema cố định giữ cho đồ thị nhất quán: nếu để LLM tự đặt nhãn, cùng một quan
hệ sẽ có nhiều cách viết khác nhau và đồ thị bị vỡ vụn. Kết quả được lưu đệm theo nội dung đơn vị, phiên bản prompt
và tên mô hình, nên chạy lại không tốn thêm lượt gọi.

**b) Chuẩn hoá và gộp.** Tên thực thể được chuẩn hoá Unicode (NFC), bỏ tiền tố chung ("mô hình PhoBERT" →
"PhoBERT") và gộp không phân biệt hoa thường. Một thực thể xuất hiện ở nhiều đơn vị được gộp thành một nút; loại
thực thể lấy theo đa số phiếu. Nhãn quan hệ ngoài schema được đưa về `liên_quan_đến`, nhãn bị động
("được_đề_xuất_bởi") được đảo chiều về dạng chủ động. Cùng một quan hệ (nguồn, loại, đích) xuất hiện nhiều lần thì
gộp thành một cạnh có **trọng số** bằng số lần xuất hiện. Mỗi thực thể và mỗi cạnh lưu danh sách chunk nhắc tới nó.
Thống kê đồ thị thu được (`python -m src.cli stats`):

| Chỉ số | Giá trị |
|---|---|
| Thực thể | 6.686 (CONCEPT 2.940, PERSON 1.067, METHOD 670, PAPER 515, DATASET 442, TASK 410, ORG 380, TOOL 152, METRIC 110) |
| Quan hệ | 8.492 (liên_quan_đến 2.009, sử_dụng 1.203, thuộc_về 1.069, tác_giả_của 1.015, giải_quyết 718, …) |
| Lượt nhắc thực thể trong chunk | 17.888 |
| Quan hệ bị loại vì sai schema (`drop_rate`) | ≈ 0,9% |
| Đơn vị trích xuất lỗi JSON | 2/843 ở lần đầu, chạy lại thì được |
| Cụm (Leiden, resolution 1.0, ≥ 3 thực thể) | 225 cụm, phủ 5.467 thực thể; kích thước trung vị 4, lớn nhất 373 |

Đồ thị khá thưa: 4.250/6.686 thực thể (64%) chỉ có ≤ 1 cạnh, và 24% quan hệ là nhãn chung `liên_quan_đến`.
Thực thể nhiều cạnh nhất: PhoBERT (251), "bài báo" (174), BERT (148), "xử lý ngôn ngữ tự nhiên" (134), CNN (126),
"luận án" (121), "mô hình" (119) — nhiều nút là danh từ chung, xem mục 6. Hình 2 vẽ một phần đồ thị quanh
PhoBERT, lấy trực tiếp từ `data/graph/graph.json`.

![Hình 2. Đồ thị con quanh PhoBERT](hinh/do_thi_phobert.png)

*Hình 2. Một phần đồ thị tri thức do LLM dựng: PhoBERT, 17 thực thể có tên riêng nối với PhoBERT từ 2 lần trở lên, và 2 thực thể cách hai bước (Devlin, Yinhan L). Nhãn trên cạnh là loại quan hệ, mũi tên chỉ chiều. Một số cạnh ngược chiều hoặc sai nghĩa ("Accuracy đánh giá trên PhoBERT", "PhoBERT cải tiến NBC") là lỗi trích xuất, giữ nguyên để phản ánh dữ liệu thật (xem mục 5.6). Bản vector: `docs/hinh/do_thi_phobert.svg`.*

**c) Chia cụm bằng thuật toán Leiden.** Leiden (Traag và cộng sự, 2019) chia các nút thành cụm sao cho cạnh bên
trong một cụm dày còn cạnh giữa các cụm thưa. Đồ thị được coi là vô hướng, có trọng số, và thuật toán tìm cách chia
tối đa hoá hàm chất lượng dạng modularity:

Q = (1 / 2m) · Σᵢⱼ [ Aᵢⱼ − γ · kᵢ · kⱼ / 2m ] · δ(cᵢ, cⱼ)

Trong đó Aᵢⱼ là trọng số cạnh giữa nút i và nút j, kᵢ là tổng trọng số các cạnh của nút i, m là tổng trọng số toàn đồ
thị, δ(cᵢ, cⱼ) bằng 1 khi hai nút cùng cụm và bằng 0 khi khác cụm, γ là tham số phân giải (γ càng lớn thì càng nhiều
cụm nhỏ; đề tài dùng γ = 1). Số hạng kᵢ · kⱼ / 2m là trọng số cạnh "kỳ vọng" nếu các cạnh được nối ngẫu nhiên, nên Q
lớn nghĩa là các cụm dày đặc hơn hẳn mức ngẫu nhiên. Leiden cải tiến thuật toán Louvain (Blondel và cộng sự, 2008) ở
chỗ bảo đảm mỗi cụm tìm được đều liên thông. Đề tài chia một tầng (bài báo gốc chia nhiều tầng lồng nhau) và giữ các
cụm có ít nhất 3 thực thể, được 225 cụm.

**d) Tóm tắt cụm.** Với mỗi cụm, LLM nhận tối đa 30 thực thể nhiều cạnh nhất, 40 quan hệ có trọng số cao nhất và 3
trích đoạn tài liệu, rồi viết một tiêu đề và một bản tóm tắt 3–6 câu. Các bản tóm tắt này là nguyên liệu của Global
search.

**e) Phân tích và định tuyến câu hỏi.** Khi có câu hỏi, một lượt gọi LLM (`ANALYZE_PROMPT`) vừa xếp câu hỏi vào
LOCAL (xoay quanh một vài thực thể có tên riêng) hoặc GLOBAL (hỏi về cả kho), vừa liệt kê các thực thể được nhắc tới.
Luật từ khoá `GLOBAL_HINTS` chỉ dùng khi LLM lỗi hoặc trả về sai định dạng.

**f) Local search.**
1. *Nối thực thể:* mỗi tên mà LLM liệt kê được nối với một nút của đồ thị theo thứ tự: khớp tên hoặc tên gọi khác →
   tìm theo từ (trùng từ 50% số từ trở lên) → cosine giữa embedding của hai tên (bge-m3) từ 0,75 trở lên. Hệ thống
   cũng quét các tên thực thể xuất hiện nguyên văn trong câu hỏi, phòng khi LLM bỏ sót. Giữ tối đa 5 thực thể xuất
   phát.
2. *Duyệt đồ thị:* nếu có từ hai thực thể trở lên, lấy đường ngắn nhất (tối đa 4 bước) giữa từng cặp; đây là phần
   dành cho câu đa bước. Đồng thời mở rộng 1–2 bước quanh mỗi thực thể. Không đi xuyên qua nút có hơn 50 cạnh (nút
   "hub" như "bài báo", "mô hình"), vì đi qua các nút này thì thực thể nào cũng nối được với nhau.
3. *Xếp hạng đường đi:* mỗi đường được chấm điểm

   điểm = 1/L + 0,05 · min(w̄, 10) + 2 · I₁ + I₂ + 1,5 · r

   Trong đó L là số cạnh của đường, w̄ là trọng số trung bình các cạnh; I₁ = 1 nếu đường nối từ hai thực thể của câu
   hỏi trở lên, I₂ = 1 nếu đường chạm tới loại thực thể mà câu hỏi hỏi tới (bằng 0 nếu không); r là tỉ lệ các loại
   quan hệ được câu hỏi gợi ý có mặt trên đường. Loại thực thể và loại quan hệ
   được gợi ý suy ra từ từ khoá trong câu hỏi ("tổ chức nào" → ORG, "dựa trên" → `sử_dụng`). Giữ 15 đường điểm cao
   nhất.
4. *Ghép ngữ cảnh:* 15 đường được viết thành câu ("PhoBERT --(sử dụng)--> RoBERTa") và đặt ở đầu ngữ cảnh. Tiếp theo
   là đoạn văn, lấy xen kẽ giữa top-5 của vector search và tối đa 5 đoạn lấy qua đồ thị (trước hết là đoạn làm bằng
   chứng cho các cạnh trên đường, sau đó là đoạn nhắc tới các thực thể trên đường), bỏ trùng; toàn bộ ngữ cảnh, kể cả
   các đường quan hệ, không quá 12.000 ký tự. LLM sinh câu trả lời bằng prompt chung.

**g) Global search (map-reduce).**
1. Chọn 5 cụm có bản tóm tắt gần câu hỏi nhất, theo cosine giữa embedding của câu hỏi và embedding của "tiêu đề +
   tóm tắt" mỗi cụm.
2. *Map:* với từng cụm (chạy song song), LLM viết một ý trả lời một phần chỉ dựa trên bản tóm tắt của cụm đó và tự
   chấm mức hữu ích từ 0 đến 100. Ý dưới 20 điểm bị bỏ.
3. *Reduce:* LLM gộp các ý còn lại thành câu trả lời hoàn chỉnh, ghi mã cụm [C#] làm nguồn. Nếu không cụm nào đủ
   điểm, câu hỏi được chuyển sang Local search.

**Điểm mạnh và hạn chế.** Trong ba phương pháp, chỉ GraphRAG có cơ chế riêng cho câu đa bước và câu tổng quan, và
nó cho thấy đường suy luận (các quan hệ đã dùng). Đổi lại:
- Chi phí dựng cao: 843 lượt gọi LLM để trích xuất và 225 lượt để tóm tắt cụm (mục 5.1). Kho tài liệu thay đổi thì
  phải dựng lại phần liên quan.
- Chất lượng phụ thuộc bước trích xuất: thực thể là danh từ chung, cạnh sai chiều hoặc sai nghĩa đều đưa nhiễu vào
  ngữ cảnh (đánh giá ở mục 5.6).
- Mỗi câu hỏi tốn thêm lượt gọi LLM: thêm 1 lượt phân tích câu hỏi ở Local; ở Global là 1 lượt phân tích, 5 lượt map
  và 1 lượt reduce. Ngữ cảnh Local dài gấp khoảng 2,7 lần hai phương pháp kia (mục 5.2).

### 4.4. Tóm tắt và cấu hình thực nghiệm

| | Naive RAG | RAG + Re-ranking | GraphRAG |
|---|---|---|---|
| Dựng thêm khi lập chỉ mục | Không | Không | Đồ thị tri thức, 225 cụm và bản tóm tắt cụm |
| Cách lấy ngữ cảnh | Top-5 theo cosine (bge-m3 + FAISS) | Top-50 theo cosine → cross-encoder chấm lại → top-5 | Local: 15 đường quan hệ + đoạn văn (top-5 vector và đoạn bằng chứng); Global: tóm tắt 5 cụm, map-reduce |
| Lượt gọi LLM mỗi câu | 1 | 1 | Local 2, Global 7 |

| Thành phần | Cấu hình |
|---|---|
| LLM sinh câu trả lời | OpenAI gpt-4o-mini, temperature 0,1 |
| LLM trích xuất đồ thị, tóm tắt cụm | gpt-4o-mini, temperature 0 |
| LLM giám khảo RAGAS | gpt-4o-mini, temperature 0; RAGAS 0.3.9, embedding cho answer_relevancy là bge-m3 |
| Phần cứng | Laptop Intel Core i5-1135G7, RAM 16 GB, **không GPU** (embedding và re-ranking chạy CPU) |
| Phần mềm | Python 3.11.9 |

## 5. Thực nghiệm và kết quả

### 5.1. Chi phí dựng hệ thống (chạy một lần)

| Bước | Thời gian | Lượt gọi LLM |
|---|---|---|
| Tạo embedding 2.723 chunk (bge-m3, CPU) — dùng chung cả 3 pipeline | 37 phút | 0 |
| Trích xuất thực thể – quan hệ (chỉ GraphRAG) | 59 phút | 843 (+2 lượt chạy lại) |
| Tóm tắt 225 cụm (chỉ GraphRAG) | 9 phút | 225 |
| Embedding tên thực thể (lưu cache ra đĩa) và tóm tắt cụm (chỉ giữ trong bộ nhớ, tính lại mỗi lần khởi động), ở câu hỏi đầu tiên cần (chỉ GraphRAG) | 7,5 + 2,1 phút | 0 |

### 5.2. Kết quả truy hồi và độ trễ (không cần LLM chấm)

Bảng đầy đủ: `results/bo_130/summary.md`. Mỗi phương pháp chạy 130 câu, không lượt nào lỗi. Độ trễ chỉ tính trên 100
câu của đợt chạy đầu, vì các câu thêm sau được chạy song song nên thời gian không so được.

| Phương pháp | Có ít nhất một nguồn đúng (125 câu) | Có bằng chứng (118 câu) | Từ chối trả lời | Latency TB | Latency trung vị |
|---|---|---|---|---|---|
| Naive RAG | 0,768 | 0,421 | 38/130 | 2,0 s | 1,7 s |
| RAG + Re-ranking | **0,888** | **0,560** | **20/130** | 45,1 s | 43,4 s |
| GraphRAG | 0,832 | 0,444 | 35/130 | 9,4 s (3,5 s nếu bỏ 2 lượt khởi tạo) | 3,2 s |

Theo loại câu hỏi:

| Loại câu | Số câu | Naive (nguồn / bằng chứng) | Re-ranking | GraphRAG |
|---|---|---|---|---|
| single-hop | 58 | 0,759 / 0,483 | **0,828 / 0,621** | 0,793 / 0,500 |
| multi-hop | 59 | 0,763 / 0,350 | **0,932 / 0,493** | 0,847 / 0,380 |
| global | 13 (8 câu có nguồn, 1 câu có bằng chứng) | 0,875 / 1,000 | 1,000 / 1,000 | 1,000 / 1,000 |

"Từ chối trả lời" là số câu trả lời bắt đầu bằng "Tôi không tìm thấy thông tin liên quan trong tài liệu." Theo loại câu
(single / multi / global): Naive 8 / 27 / 3, Re-ranking 4 / 14 / 2, GraphRAG 8 / 25 / 2.

Cách đọc bảng:
- **Re-ranking tìm được nhiều bằng chứng nhất.** So từng câu với Naive, Re-ranking hơn 33 câu và thua 5 câu (chênh
  +0,139; p < 0,001). GraphRAG hơn Naive 8 câu và thua 1 câu, nhưng mức chênh chỉ +0,023 (p = 0,015).
- **Câu multi-hop mới khó hơn hẳn câu cũ.** Naive từ chối 27/59 câu multi-hop. GraphRAG gần như không giảm được con số
  này (25/59), còn Re-ranking giảm một nửa (14/59).
- **"Có ít nhất một nguồn đúng" và "có bằng chứng" có lợi sẵn cho GraphRAG.** Local search lấy top-5 của vector search **cộng thêm**
  chunk và đường đi từ đồ thị. Ở đợt chạy 100 câu, trung bình GraphRAG đưa cho LLM 24 đoạn ngữ cảnh / 5.660 ký tự, gấp
  khoảng 2,7 lần Naive và Re-ranking (5 đoạn / ~2.100 ký tự). Mục 5.7 so sánh truy hồi khi tăng số đoạn của Naive RAG.
- **Dòng global gần như không phân biệt được ba phương pháp**, vì chỉ 8 câu có nguồn và 1 câu có bằng chứng.
- **Độ trễ:** Re-ranking chậm vì cross-encoder chấm 50 cặp (câu hỏi, chunk) trên CPU, mất trung bình 43 s mỗi câu.
  Trên GPU bước này sẽ nhanh hơn nhiều, nhưng thí nghiệm này không đo. GraphRAG Local mất ~3,3 s, Global search mất
  ~15 s vì map-reduce trên 5 cụm. Hai lượt chậm bất thường (454 s ở s022, 143 s ở m028) là bước tạo embedding cho tên
  thực thể và tóm tắt cụm ở lần đầu.

**Độ bao phủ nguồn trên câu đa bước.** Trên các câu multi-hop, theo thứ tự Naive RAG, Re-ranking và GraphRAG rút gọn, tỉ lệ đủ mọi nguồn (khớp đến trang khi có nhãn trang) là 0,017 / 0,220 / 0,052, còn tỉ lệ đủ mọi tệp (bỏ qua trang) là 0,390 / 0,492 / 0,500. Trên toàn bộ câu có nguồn chuẩn, hai chỉ số này của GraphRAG dùng 122/125 câu vì thiếu chi tiết nguồn ở m028, g003 và g009. Riêng multi-hop, GraphRAG dùng 58/59 câu, hai phương pháp còn lại dùng đủ 59 câu.

**Đối chứng truy hồi ngoại tuyến.** BM25 và RRF là baseline phụ, chỉ đo truy hồi trên bộ 130 câu. Bảng dưới dùng 118 câu có nhãn bằng chứng và 125 câu có nguồn chuẩn. @5 và @12 là số đoạn giữ lại. RRF kết hợp thứ hạng của BM25 và tìm kiếm vector. Nhóm không sinh hay chấm câu trả lời cho các đối chứng này.

| Đối chứng | Có bằng chứng | Có ít nhất một nguồn đúng | Đủ mọi nguồn | Đủ mọi tệp |
| --- | --- | --- | --- | --- |
| BM25@5 | 0,415 | 0,712 | 0,264 | 0,664 |
| BM25@12 | 0,506 | 0,864 | 0,384 | 0,752 |
| RRF@5 | 0,440 | 0,768 | 0,264 | 0,632 |
| RRF@12 | 0,606 | 0,912 | 0,448 | 0,824 |

### 5.3. Điểm RAGAS (LLM giám khảo)

RAGAS 0.3.9, giám khảo gpt-4o-mini. **Phạm vi:** 86 câu của đợt 1 không đổi câu hỏi hay đáp án (56 single-hop, 21
multi-hop, 9 global). 44 câu còn lại (31 câu mới hoặc đổi câu hỏi, 13 câu đổi đáp án) không có điểm RAGAS, vì kết luận
chính dựa trên điểm người chấm ở mục 5.4.

| Phương pháp | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---|---|---|
| Naive RAG | 0,671 | 0,564 | 0,870 | 0,528 |
| RAG + Re-ranking | **0,746** | **0,622** | **0,927** | 0,517 |
| GraphRAG | 0,667 | 0,526 | 0,389 | **0,574** |

Theo loại câu (Faithfulness / Answer Relevancy / Context Precision / Context Recall):

| Loại câu | Naive RAG | RAG + Re-ranking | GraphRAG |
|---|---|---|---|
| single-hop (56) | 0,724 / 0,589 / 0,860 / 0,569 | 0,783 / 0,659 / 0,912 / 0,591 | 0,709 / 0,572 / 0,288 / 0,628 |
| multi-hop (21) | 0,521 / 0,511 / 0,887 / 0,440 | 0,617 / 0,546 / 0,971 / 0,397 | 0,541 / 0,411 / 0,514 / 0,496 |
| global (9) | 0,687 / 0,529 / 0,889 / 0,482 | 0,811 / 0,569 / 0,920 / 0,336 | 0,702 / 0,516 / 0,728 / 0,418 |

Cách đọc:
- **Câu từ chối kéo Faithfulness và Answer Relevancy về 0.** RAGAS chấm câu "Tôi không tìm thấy thông tin…" 0 điểm ở
  cả hai độ đo, dù từ chối không phải là bịa. Nếu bỏ các câu từ chối, Faithfulness của ba phương pháp gần như bằng nhau:

  | Phương pháp (số câu còn lại) | Faithfulness | Answer Relevancy |
  |---|---|---|
  | Naive RAG (71) | 0,812 | 0,683 |
  | RAG + Re-ranking (78) | 0,822 | 0,686 |
  | GraphRAG (70) | 0,820 | 0,647 |

  Vậy phần lớn khoảng cách ở hai độ đo này đến từ **số câu từ chối**, không phải từ mức độ bịa.
- **Context Precision của GraphRAG thấp (0,389) một phần do cách tính.** Giám khảo chấm từng đoạn ngữ cảnh có hữu ích
  không, và phạt khi đoạn hữu ích đứng sau. Ngữ cảnh GraphRAG mở đầu bằng ~15 dòng quan hệ ngắn, nên bị phạt nặng.
  Con số này đồng thời phản ánh đúng vấn đề nhiễu ở Ca 2 và Ca 4. Do định dạng ngữ cảnh khác nhau, không nên so trực
  tiếp độ đo này giữa GraphRAG và hai phương pháp còn lại.
- **Context Recall: GraphRAG cao nhất** (0,574), khớp với việc GraphRAG lấy nhiều ngữ cảnh hơn. Re-ranking có recall
  thấp hơn Naive ở multi-hop và global, khớp với Ca 6 (mất đa dạng tài liệu).

### 5.4. Chấm tay và so sánh với RAGAS

**Cách chấm.** Mỗi câu trả lời được so với đáp án chuẩn và chấm 3 mức:
- **đúng = 1**: đủ các ý chính, không có thông tin sai.
- **một phần = 0,5**: đúng hướng nhưng thiếu ý quan trọng, hoặc ý chính đúng nhưng kèm chi tiết phụ sai.
- **sai = 0**: sai ý chính, bịa, lạc đề, hoặc từ chối trả lời.

**Người chấm và câu được chấm.**
- Bốn thành viên trong nhóm chấm trên file Excel riêng. Chủ dự án xác nhận chấm tay, không dùng AI. Tên phương pháp bị thay bằng nhãn A, B, C… xáo thứ tự riêng cho
  từng câu hỏi. Mọi câu trả lời của một câu hỏi do cùng một người chấm.
- Chấm 74 câu hỏi: 31 câu mới, 13 câu đổi đáp án, và 30 câu lấy ngẫu nhiên theo tỉ lệ loại câu từ 86 câu cũ còn lại.
- 73 câu có đủ điểm. Câu m040 bị loại vì người chấm để trống 3 dòng và ghi chú rằng câu trả lời đúng hơn đáp án chuẩn.
- Vì câu cũ chỉ chấm một mẫu, mỗi câu được nhân trọng số bằng số câu thật chia cho số câu đã chấm trong cùng nhóm và
  cùng loại câu. Điểm dưới đây là ước lượng cho cả 130 câu. Lệnh tính lại: `python -m src.evaluation.team_grading`.

**Độ đồng thuận.** 16 câu hỏi (64 dòng) được hai người chấm độc lập. Hai người cho cùng mức ở 68,8% số dòng, Cohen's kappa
0,355 (kappa có trọng số bậc hai 0,51). Đây là mức đồng thuận **thấp đến trung bình**. Cả 20 dòng lệch đều chỉ lệch một
mức, không có dòng nào người này chấm đúng mà người kia chấm sai. Các dòng lệch lấy trung bình điểm hai người.

| Loại câu (số câu chấm) | Naive RAG | RAG + Re-ranking | GraphRAG |
|---|---|---|---|
| single-hop (22) | 0,512 | **0,584** | 0,500 |
| multi-hop (44) | 0,274 | **0,430** | 0,215 |
| global (7) | 0,308 | **0,500** | 0,385 |
| **Cả bộ (73 câu, có trọng số)** | 0,384 | **0,506** | 0,359 |

**Chênh lệch có ý nghĩa không?** Kiểm định hoán vị theo cặp (cùng câu hỏi, đổi dấu ngẫu nhiên 20.000 lần) và khoảng tin
cậy bootstrap 95% lấy mẫu lại trong từng nhóm câu:

| So sánh | Loại câu | Chênh lệch | KTC 95% | p | Hơn / thua (câu) |
|---|---|---|---|---|---|
| Re-ranking − Naive | cả bộ | +0,122 | [+0,057; +0,194] | < 0,001 | 22 / 4 |
| Re-ranking − Naive | multi-hop | +0,156 | [+0,070; +0,246] | 0,002 | 16 / 3 |
| GraphRAG − Naive | cả bộ | −0,025 | [−0,080; +0,029] | 0,41 | 9 / 8 |
| GraphRAG − Naive | multi-hop | −0,059 | [−0,144; +0,018] | 0,26 | 4 / 6 |
| Re-ranking − GraphRAG | cả bộ | +0,147 | [+0,070; +0,226] | < 0,001 | 22 / 6 |
| Re-ranking − GraphRAG | multi-hop | +0,216 | [+0,109; +0,326] | < 0,001 | 16 / 2 |

- **Re-ranking tốt hơn hai phương pháp còn lại một cách có ý nghĩa**, cả trên toàn bộ và riêng ở câu multi-hop.
- **GraphRAG và Naive không khác nhau.** Ở câu multi-hop, loại câu GraphRAG được kỳ vọng mạnh, cũng không có dấu hiệu
  GraphRAG hơn.
- **Kết luận không phụ thuộc một người chấm.** Bỏ điểm của bất kỳ ai trong bốn người, hoặc bỏ hết các dòng lệch, hoặc
  lấy điểm thấp hơn hay cao hơn ở các dòng lệch, thứ tự vẫn là Re-ranking > Naive > GraphRAG.

**So với RAGAS.** Tương quan Spearman giữa điểm người chấm và từng độ đo, trên 90 câu trả lời có cả hai loại điểm (30
câu hỏi × 3 phương pháp):

| Độ đo RAGAS | Cả 90 câu trả lời | Bỏ 16 câu từ chối (74) |
|---|---|---|
| Faithfulness | 0,48 | 0,07 |
| Answer Relevancy | 0,46 | 0,09 |
| Context Precision | 0,12 | 0,01 |
| Context Recall | 0,44 | **0,34** |

- **Faithfulness và Answer Relevancy chủ yếu đang phát hiện câu từ chối.** Bỏ câu từ chối thì tương quan gần như mất
  hẳn. Điều này hợp lý với Faithfulness: nó đo "có bám ngữ cảnh không", không đo "có đúng và đủ không".
- **Context Recall bám điểm người chấm tốt nhất** khi bỏ câu từ chối. Đây cũng là độ đo RAGAS duy nhất ở đây dùng đáp án
  chuẩn. Tuy vậy nó đo ngữ cảnh chứ không đo câu trả lời: GraphRAG có Context Recall cao nhất nhưng điểm người chấm
  thấp nhất. Nghĩa là GraphRAG lấy được thông tin, nhưng LLM không dùng được trong ngữ cảnh dài và nhiễu (Ca 2, Ca 4).

**So với LLM chấm thay người.** Trước khi nhóm chấm, một tác tử AI đã chấm mù 100 câu của đợt 1 theo cùng thang điểm, cho
kết quả Naive 0,450, Re-ranking 0,570, GraphRAG 0,435. Trên 90 câu trả lời trùng với phần nhóm chấm, AI và người cho cùng
điểm ở 72%, nhưng AI **chấm dễ hơn** (trung bình 0,583 so với 0,469). AI xếp đúng thứ hạng ba phương pháp, song không nên
dùng điểm tuyệt đối của AI thay cho người. Điểm AI không được dùng trong các bảng ở trên.

### 5.5. Thí nghiệm bổ sung: sửa định tuyến Local/Global, chạy lại 13 câu global

**Mục đích.** Ở lượt chính, 11/13 câu global bị đưa vào Local search (Ca 1), nên Global search gần như chưa được đánh
giá. Thí nghiệm này sửa bước định tuyến rồi chạy lại GraphRAG trên 13 câu global, để tách hai câu hỏi: (a) bộ định
tuyến mới có chọn đúng không; (b) khi được chọn đúng, Global search có cho câu trả lời tốt hơn không.

**Thay đổi.**
- Prompt cũ định nghĩa GLOBAL là câu hỏi về "xu hướng / tổng quan / chủ đề chính của cả kho". Prompt mới đảo cách
  định nghĩa: LOCAL **chỉ khi** câu hỏi xoay quanh thực thể có tên riêng (người, mô hình, công cụ, bộ dữ liệu, bài báo,
  tổ chức) hoặc một tài liệu cụ thể; mọi câu hỏi liệt kê / tổng hợp trên cả kho (phương pháp, công cụ, bộ dữ liệu,
  độ đo, khó khăn, hạn chế, tài liệu) là GLOBAL.
- Thêm biến `GRAPH_SEARCH_MODE` (`auto` / `local` / `global`) để ép một chế độ, dùng cho cấu hình "ép Global" bên dưới.
- Mọi thứ khác giữ nguyên: top-5 cụm, ngưỡng điểm map 20, cùng LLM sinh câu trả lời và cùng giám khảo RAGAS.
- Hai lượt chạy: (1) prompt mới, chạy 13 câu global cộng 2 câu single-hop bị prompt mới chuyển sang Global (s044,
  s058); (2) ép Global cho cả 13 câu global. Chấm RAGAS 28 câu trả lời, không lượt nào lỗi.

**Lưu ý về đáp án.** Mục này chạy trước khi rà câu hỏi, nên dùng câu hỏi và đáp án của đợt 1. Bốn câu global (g002, g003,
g004, g007) sau đó đã sửa đáp án hoặc câu hỏi, vì vậy số ở đây chỉ dùng để so các cấu hình trong mục này với nhau.

**Lưu ý về tính khách quan.** Prompt được sửa *sau khi* đã xem lỗi trên chính bộ câu hỏi đánh giá. Đã thử 3 phiên bản
và giữ phiên bản khớp nhãn nhiều nhất; hai phiên bản bị loại chỉ đưa được 6/13 và 5/13 câu global vào Global (phiên
bản thứ hai còn chuyển nhầm 3 câu multi-hop). Vì vậy độ chính xác định tuyến dưới đây là con số lạc quan.

Kết quả định tuyến:

| Prompt định tuyến | single-hop → Global | multi-hop → Global | global → Global |
|---|---|---|---|
| Cũ (lượt chính) | 0/58 | 1/29 (m028) | 2/13 |
| Mới — chỉ chạy bước phân loại trên 100 câu | 2/58 (s044, s058) | 1/29 (m028) | 9/13 |
| Mới — trong lượt chạy lại | 2/2 (s044, s058) | không chạy lại | 11/13 (trừ g006, g013) |

- Bộ phân loại là gpt-4o-mini ở temperature 0,1. Vì vậy các câu nằm sát ranh giới (g004, g011) đổi kết quả giữa hai
  lần chạy: 9/13 ở lần phân loại riêng, 11/13 ở lượt chạy lại.
- g006 ("PhoBERT được dùng trong những nghiên cứu nào của kho") xoay quanh một tên riêng, nên theo định nghĩa mới
  được xếp LOCAL. Câu này có cấu trúc giống hệt các câu multi-hop m007, m019, m029. Nghĩa là hai nhãn "global" và
  "multi-hop" trong bộ câu hỏi có chỗ chồng lấn; cần xem lại khi rà câu hỏi.

Kết quả trên 13 câu global (Naive và Re-ranking lấy từ lượt chính để đối chiếu):

| Cấu hình | Số câu chạy Global | Từ chối | Faithfulness | Answer Rel. | Ctx Precision | Ctx Recall | Latency trung vị |
|---|---|---|---|---|---|---|---|
| Naive RAG | – | 4 | 0.630 | 0.463 | 0.913 | **0.564** | 1.5 s |
| RAG + Re-ranking | – | 2 | **0.773** | **0.544** | **0.945** | 0.412 | 30.6 s |
| GraphRAG, prompt cũ (lượt chính) | 2 | 3 | 0.628 | 0.460 | 0.717 | 0.539 | 3.1 s |
| GraphRAG, prompt mới | 11 | 2 | 0.528 | 0.319 | 0.834 | 0.183 | 13.6 s |
| GraphRAG, ép Global | 13 | 0 | 0.635 | 0.360 | 0.917 | 0.099 | 14.1 s |

"Có ít nhất một nguồn đúng" không có trong bảng vì cả năm cấu hình đều bằng nhau (0,875 trên 8 câu có nguồn), không phân biệt được.

Cách đọc:
- **Đưa câu global vào Global search làm GraphRAG kém đi, không tốt lên.** So với lượt chính, Answer Relevancy giảm
  từ 0,460 xuống 0,319 (prompt mới) và 0,360 (ép Global); Context Recall giảm từ 0,539 xuống 0,183 và 0,099.
  Faithfulness gần như không đổi.
- **Không còn câu từ chối nguyên mẫu, nhưng câu trả lời Global hay rào đón.** 11/13 câu trả lời ép Global có ý kiểu
  "không có thông tin cụ thể về…" (lượt chính: 5/13). RAGAS chấm Answer Relevancy = 0 cho câu trả lời lảng tránh như
  vậy.
- **Nút thắt là bước chọn cụm, không phải định tuyến.**
  - Global search chỉ đọc 5 trong 225 cụm, chọn theo cosine với câu hỏi. Với câu hỏi rộng, các cụm được chọn thường
    nhỏ và lệch chủ đề. Ví dụ g004 (công cụ tách từ) lấy cụm "Thuật toán phân cụm K-means và ngữ cảnh động từ".
    g007 (bộ dữ liệu) lấy cụm "Universal Dependencies v1 và Nivre Joakim", sinh ra từ danh mục tài liệu tham khảo
    của tt03 (lỗi đã nêu ở mục 7).
  - Tóm tắt cụm không giữ những chi tiết mà đáp án chuẩn cần (tên bộ dữ liệu, quy mô, tên tài liệu). Vì vậy Context
    Precision cao nhưng Context Recall rất thấp: ngữ cảnh đúng chủ đề nhưng thiếu chi tiết.
- **Global giúp ở vài câu mà Local từ chối.** g001 (các nhóm bài toán): Local từ chối, Global trả lời được
  (Faithfulness 1,00 / Answer Relevancy 0,61). g010 (hạn chế chung): Local từ chối, ép Global đạt Answer Relevancy
  0,82.
- **RAGAS chấm cao một câu trả lời sai (g013, ép Global).** Câu hỏi về các luận án trong kho. Global trả lời luận án
  "Active Learning for Text Classification" của Rong Hu (Dublin). Đây là công trình mà pl02 *trích dẫn*, không phải
  tài liệu trong kho; cụm C97 sinh ra từ phần tổng quan và tài liệu tham khảo của pl02. Câu trả lời vẫn được
  Faithfulness 1,00 và Answer Relevancy 0,72 vì nó đúng với ngữ cảnh; chỉ Context Recall = 0 cho thấy có vấn đề. Đây
  là thêm một bằng chứng cho câu hỏi nghiên cứu (ii).
- **Cái giá ở câu single-hop.** Hai câu s044 và s058 bị prompt mới đưa vào Global.
  - s058 (thách thức khi phát hiện tin giả tiếng Việt): Faithfulness giảm từ 1,00 xuống 0,38, vì câu trả lời Global
    thêm các ý chung chung không có trong tài liệu.
  - s044: mất bằng chứng (từ 0,5 xuống 0), Context Recall giảm từ 0,67 xuống 0,33.
- **Độ trễ.** Global mất khoảng 14 s (5 lượt map và 1 lượt reduce), gấp khoảng 4,5 lần Local. Câu đầu tiên của mỗi
  lượt mất thêm khoảng 3 phút để tạo embedding cho tóm tắt cụm; con số trung vị không bị ảnh hưởng.

**Kết luận thí nghiệm.** Với cấu hình hiện tại (5 cụm chọn theo cosine, đồ thị thưa, có cụm sinh ra từ tài liệu tham
khảo), Local search trả lời câu global tốt hơn Global search, vì Local đã gồm sẵn top-5 chunk của vector search. Vì vậy
lỗi định tuyến ở lượt chính **không** khiến GraphRAG bị đánh giá thấp hơn thực lực. Muốn Global search có ích, cần sửa
bước chọn và tóm tắt cụm, ví dụ map trên toàn bộ cụm ở một cấp như GraphRAG gốc, và lọc cụm sinh từ tài liệu tham
khảo; sửa định tuyến thì không đủ. Mẫu chỉ có 13 câu và mỗi cấu hình chạy một lần, nên đây là kết luận sơ bộ. Kết quả
thô nằm ở `results/global_rerun/auto/` và `results/global_rerun/forced/`.

### 5.6. Đánh giá đồ thị tri thức bằng bộ nhãn chuẩn, so với đồ thị dựng không dùng LLM

**Mục đích.** Các mục trên chỉ đánh giá đồ thị gián tiếp, qua chất lượng hỏi–đáp, và phần lớn dùng LLM làm giám khảo
(RAGAS). Mục này đánh giá **trực tiếp** đồ thị bằng một bộ nhãn chuẩn, và so đồ thị LLM với một đồ thị đối chứng dựng
**không dùng LLM**. Bộ nhãn chuẩn do **AI gán nháp, nhóm duyệt**, không phải người gán từ đầu (xem "Bản chuẩn").

**Hai đồ thị.**
- *LLM*: đồ thị dùng ở các mục trên — gpt-4o-mini trích thực thể, quan hệ theo schema cố định (mục 4.3).
- *Luật* (`src/graph/rule_extract.py`, lệnh `build-graph --extractor rules`):
  - Thực thể: mẫu tên kỹ thuật (viết tắt in hoa, CamelCase, chữ kèm số: CNN, PhoBERT, F1-score), cụm tiếng Anh viết
    hoa từng từ, họ người Việt + âm tiết viết hoa, tiền tố tổ chức ("Trường Đại học", "Viện"…), từ điển bài toán và
    khái niệm tiếng Việt do nhóm soạn. Loại thực thể lấy theo từ điển tên, rồi theo từ đứng trước ("bộ dữ liệu X",
    "độ đo X"), mặc định METHOD.
  - Quan hệ: mẫu câu giữa hai thực thể trong cùng câu ("X dựa trên Y" → `sử_dụng`, "X do Y phát triển" → Y `đề_xuất`
    X, "so sánh X với Y"…), dùng chung quan hệ cho phần liệt kê, chủ ngữ đầu câu cho mệnh đề sau dấu phẩy. Hai thực
    thể đứng sát nhau mà không khớp mẫu nào → `liên_quan_đến` (đồng xuất hiện).
  - Kết quả đi qua đúng bước chuẩn hoá và gộp của bản LLM, nên hai đồ thị chỉ khác nhau ở khâu trích xuất.

**Cách đánh giá.**
- Đoạn chấm: 29 đoạn văn trọn vẹn, 628–994 ký tự, mỗi tài liệu một đoạn (hai tài liệu dài nhất mỗi tài liệu hai
  đoạn; cx12 bị loại vì hỏng font ở mọi trang). Chọn theo quy tắc cố định: bắt đầu ở trang giữa tài liệu, lấy đoạn văn
  đầu tiên đạt yêu cầu (`docs/HUONG_DAN_GAN_NHAN.md` mục 1). Người chọn đoạn không xem output của hệ thống;
  từng quyết định ghi ở `data/eval/kg_gold/nhat_ky_chon_doan.md`. Bốn đoạn của ba tài liệu bị mất dấu cách khi trích
  chữ từ PDF đã được tách chữ dính để dễ đọc; khi chấm, tên được so khớp bỏ qua dấu cách.
- Bản chuẩn: mỗi đoạn được hai tác tử AI gán nhãn độc lập theo cùng hướng dẫn (`docs/HUONG_DAN_GAN_NHAN.md`). Độ đồng
  thuận giữa hai lượt: F1 thực thể 0,916 (tên + loại), F1 quan hệ 0,779 (đủ nhãn). AI phân xử 83 chỗ bất đồng theo hướng dẫn thành bản chung: 205 thực thể, 119 quan hệ; từng chỗ
  ghi trong `data/eval/kg_gold/chung/can_duyet.csv` kèm đề xuất giữ / bỏ và lý do. Khi duyệt, nhóm bỏ thêm 10 tên riêng chỉ là bối cảnh (YouTube, trang báo nguồn dữ liệu, tên người ví dụ…), còn 195 thực thể, 115 quan hệ. Vì bản chuẩn do LLM soạn, kết
  quả có thể nghiêng về đồ thị LLM.
- Độ đo (`kg-eval`): precision / recall / F1 của thực thể (tên + loại; chỉ tên) và quan hệ (đủ nhãn; bỏ cạnh
  `liên_quan_đến`; chỉ cặp thực thể). Độ đồng thuận giữa hai lượt gán = F1 của lượt thứ hai so với lượt thứ nhất.
- Luật được viết và chỉnh **trước** khi chọn đoạn chấm, dựa trên các câu tự đặt và vài kết quả lấy ngẫu nhiên trên
  toàn kho; sau khi chọn đoạn thì không chỉnh luật nữa.
- Đồ thị LLM trích xuất theo đơn vị 1.500 ký tự; nguồn của từng thực thể / cạnh được gán về chunk bằng cách dò tên
  trong chunk. Cách gán này có thể làm đồ thị LLM bị tính thừa ở một đoạn; đồ thị luật trích xuất theo từng chunk nên
  không gặp vấn đề này.

**Cấu trúc hai đồ thị (toàn kho):**

| Chỉ số | LLM | Luật |
|---|---|---|
| Thực thể | 6.686 | 2.365 |
| Quan hệ (trong đó có nhãn rõ, không phải `liên_quan_đến`) | 8.492 (6.483) | 1.898 (180) |
| Bậc trung bình | 2,40 | 1,41 |
| Thực thể có ≤ 1 cạnh | 64% | 75% |
| Thành phần liên thông lớn nhất / tổng thực thể | 69% | 31% |
| Số cụm Leiden | 225 | 111 |
| Loại thực thể nhiều nhất | CONCEPT 44%, PERSON 16%, METHOD 10% | METHOD 75%, PERSON 10%, ORG 7% |
| Chi phí dựng | ~68 phút, 1.068 lượt gọi LLM | ~9 giây, không gọi LLM |

Đồ thị luật nhỏ hơn nhiều và gần như chỉ có cạnh đồng xuất hiện: văn bản học thuật hiếm khi viết đúng mẫu "X dùng
Y" (chủ ngữ thường là "chúng tôi", "mô hình này"), còn LLM suy ra quan hệ từ ngữ cảnh rộng hơn. Số liệu cấu trúc
không cho biết đồ thị nào **đúng** hơn — LLM nhiều cạnh hơn nhưng có thể nhiều cạnh sai (mục 6) — nên cần bản chuẩn.

**Kết quả so với bản chuẩn (18/11/2026):** 29 đoạn, 195 thực thể và 115 quan hệ chuẩn
(`python -m src.cli kg-eval`, chi tiết ở `results/kg_eval/bao_cao.md`). Với mỗi đoạn, chỉ tính những thực thể của đồ
thị có tên xuất hiện trong chính đoạn và quan hệ có cả hai đầu xuất hiện trong đoạn.

| Đồ thị | Thực thể (tên + loại) P / R / F1 | Thực thể (chỉ tên) F1 | Quan hệ (đủ nhãn) P / R / F1 | Quan hệ có nhãn rõ P / R / F1 | Cặp thực thể F1 |
|---|---|---|---|---|---|
| LLM | 0,343 / **0,579** / **0,431** | **0,492** | **0,109** / **0,191** / **0,139** | 0,099 / **0,154** / **0,121** | **0,227** |
| Luật | **0,523** / 0,287 / 0,371 | 0,457 | 0,042 / 0,017 / 0,025 | **0,250** / 0,019 / 0,036 | 0,101 |

Cách đọc:
- **Thực thể: LLM tìm được nhiều hơn, luật chính xác hơn.** LLM bắt được 58% thực thể chuẩn nhưng chỉ 34% thực thể
  nó đưa ra khớp nhãn — phần thừa chủ yếu là danh từ chung ("đối tượng", "khái niệm", "tiếng Việt", "độ chính xác và
  tin cậy cao"). Luật đúng 52% nhưng chỉ bắt được 29%, hụt nhiều ở khái niệm và bài toán tiếng Việt nằm ngoài từ điển.
  Với tên mô hình / phương pháp (METHOD), cả hai đều tốt nhất (F1 0,76 và 0,67).
- **Quan hệ có tỉ lệ khớp nhãn thấp.** Trong số quan hệ do LLM trích xuất, 11% quan hệ khớp đúng tuyệt đối với bộ nhãn (AI gán, nhóm duyệt). Độ bao phủ là 19%. Nhiều quan hệ có đầu mút là
  danh từ chung ("bài báo đề_xuất bộ dữ liệu") hoặc sai nhãn. Luật chỉ bắt được 2% vì văn bản hiếm khi viết đúng mẫu
  câu cố định; khi khớp mẫu thì có nhãn rõ đúng 25%.
- Kết quả này khớp với phân tích lỗi ở mục 6: nhiễu trong đồ thị LLM (thực thể chung chung, quan hệ trích sai) là
  nguyên nhân khiến GraphRAG lấy được ngữ cảnh nhưng trả lời không tốt hơn.

Hạn chế của phép chấm này:
- Mẫu nhỏ: 115 quan hệ chuẩn, nhiều loại quan hệ chỉ có 2–8 nhãn.
- Đồ thị LLM trích xuất theo đơn vị 1.500 ký tự; một quan hệ được nói ở chỗ khác trong cùng đơn vị nhưng có hai đầu
  mút cùng xuất hiện trong đoạn chấm vẫn bị tính cho đoạn đó, nên precision quan hệ của LLM có thể bị tính thấp hơn
  thực tế một chút.

### 5.7. Ba thí nghiệm cải tiến phần đồ thị

Kết quả ở mục 5.4 đặt ra ba câu hỏi: GraphRAG thua do nhiễu, do điều kiện so sánh khác nhau, hay do dùng đồ thị sai chỗ?
Mỗi câu hỏi ứng với một thí nghiệm, chạy trên cả 130 câu. GraphRAG rút gọn không dùng một cấu hình prompt định tuyến duy nhất. Kết quả chính dùng lại câu trả lời từ đợt 100 câu cũ, còn các câu mới và biến thể lọc từ chung dùng prompt mới. Chênh lệch giữa hai cấu hình không tách được tác động của bộ lọc.

**Các bản thí nghiệm.**

| Bản | Thay đổi | Trả lời câu hỏi |
|---|---|---|
| GraphRAG (lọc từ chung) | Không cho thực thể chung chung làm điểm xuất phát trên đồ thị | Bớt nhiễu có giúp không? |
| Naive RAG (12 đoạn) | Tăng từ 5 lên 12 đoạn, gần bằng lượng ngữ cảnh của GraphRAG | Tỉ lệ có bằng chứng thay đổi thế nào? |
| Re-ranking 30 (vector) | Reranker chọn 5 trong 30 đoạn vector | Mốc cho hai bản dưới |
| Re-ranking 30 (vector + đồ thị) | Reranker chọn 5 trong 20 đoạn vector + 10 đoạn đồ thị | Cùng 30 ứng viên, đồ thị chọn có tốt hơn vector? |
| Re-ranking 30 (vector + đồ thị + quan hệ) | Như trên, nhưng đoạn thứ 5 nhường chỗ cho các quan hệ tốt nhất | Đưa quan hệ vào ngữ cảnh có ích không? |
| Re-ranking 50 + đồ thị 10 | 50 đoạn vector **cộng thêm** 10 đoạn đồ thị | Đồ thị có mang về thứ mà top-50 bỏ sót không? |

Thực thể bị coi là chung chung khi xuất hiện ở ít nhất 25% số tài liệu **và** ít nhất một nửa số lần xuất hiện viết
thường ("bài báo", "mô hình", "bộ dữ liệu"). Tên chỉ có một ký tự cũng bị loại. Tiêu chí này tính từ kho tài liệu, không
dựa vào bộ câu hỏi, và loại 399/6.686 thực thể.

**Tập ứng viên có chứa bằng chứng không?** Tỉ lệ cụm từ bằng chứng nằm trong tập đoạn trước khi rerank (118 câu):

| Tập ứng viên | Tất cả | Multi-hop |
|---|---|---|
| 5 đoạn vector (Naive RAG) | 0,421 | 0,350 |
| 12 đoạn vector | 0,599 | 0,511 |
| 30 đoạn vector | 0,757 | 0,701 |
| 20 đoạn vector + 10 đoạn đồ thị | 0,714 | 0,665 |
| 50 đoạn vector | 0,816 | 0,785 |
| 50 đoạn vector + 10 đoạn đồ thị | **0,835** | **0,805** |

**Kết quả cuối.** Điểm người chấm tính như mục 5.4. Hai bản không chấm tay chỉ có số đo tự động.

| Bản | Có bằng chứng | Từ chối | Token-F1 | Điểm người chấm |
|---|---|---|---|---|
| Naive RAG | 0,421 | 38 | 0,269 | 0,384 |
| Naive RAG (12 đoạn) | **0,599** | 30 | 0,304 | không chấm |
| GraphRAG | 0,444 | 35 | 0,262 | 0,359 |
| GraphRAG (lọc từ chung) | 0,468 | 34 | 0,270 | 0,414 |
| RAG + Re-ranking | 0,560 | **20** | 0,332 | 0,506 |
| Re-ranking 30 (vector) | 0,569 | **20** | **0,335** | **0,509** |
| Re-ranking 30 (vector + đồ thị) | 0,553 | **20** | 0,333 | không chấm |
| Re-ranking 30 (vector + đồ thị + quan hệ) | 0,529 | 25 | 0,315 | 0,457 |
| Re-ranking 50 + đồ thị 10 | 0,564 | **20** | 0,334 | 0,506 |

**Thí nghiệm 1 — Hai cấu hình khác cả bộ lọc lẫn prompt định tuyến.**
- Điểm chấm tay của bản gốc và biến thể lần lượt là 0,359 và 0,414 (+0,055; KTC 95% [0,000; +0,112]; p = 0,088), hơn ở 9 câu và thua ở 5 câu.
- Hai câu m018 và s006 có câu trả lời gần như giống nhau nhưng nhận điểm khác nhau. Sự thiếu nhất quán này làm tăng độ bất định của ước lượng.
- Chưa thấy khác biệt có ý nghĩa giữa biến thể và Naive (+0,031; p = 0,35). Các cụm như "luận án tiến sĩ" vẫn lọt qua.

**Thí nghiệm 2 — Truy hồi với ngân sách ngữ cảnh khác nhau.**
- Khi Naive được đưa 12 đoạn, tỉ lệ có bằng chứng là 0,599, cao hơn GraphRAG 0,155 (p < 0,001; hơn 33 câu, thua 3 câu). Naive RAG 12 đoạn chưa được chấm câu trả lời. Chỉ có thể so sánh khả năng truy hồi bằng chứng.
- Khi cùng có 30 ứng viên, thay 10 đoạn vector bằng 10 đoạn đồ thị làm tập ứng viên **kém đi** (0,757 xuống 0,714).

**Thí nghiệm 3 — đồ thị đưa ứng viên cho reranker: gần như không đổi kết quả.**
- Cộng thêm 10 đoạn đồ thị vào top-50 có mang về bằng chứng mới ở 5 câu (s025, s040, m016, m020, m057), nâng tập ứng
  viên từ 0,816 lên 0,835. Đây là đóng góp thật của đồ thị, nhưng nhỏ.
- Sau rerank, 119/130 câu có đúng 5 đoạn như Re-ranking thường. Bằng chứng cuối chỉ tăng 0,004 và điểm người chấm bằng
  nhau. Đoạn mới có mặt trong tập ứng viên nhưng hiếm khi được chọn vào 5 đoạn cuối.
- Đưa thẳng các quan hệ vào ngữ cảnh làm điểm giảm (0,509 xuống 0,457; p = 0,06; thua 10 câu, hơn 4 câu), khớp với chất
  lượng quan hệ thấp đo ở mục 5.6.

**Kết luận.** Với kho 28 tài liệu, top-50 của vector search đã chứa phần lớn bằng chứng (0,816), nên đồ thị còn rất ít chỗ
để bổ sung. Khâu quyết định là chọn đúng 5 đoạn cuối, và đó là việc reranker làm tốt.

## 6. Phân tích lỗi

Ca 1–6 lấy từ đợt chạy 100 câu đầu (`results/answers.jsonl`), Ca 7–8 từ các câu thêm sau; mã lỗi theo bảng E1–E6 ở `docs/HUONG_DAN.md` mục 7.

**Ca 1 — E5, chọn sai Local/Global.** Chỉ 2/13 câu global (g002, g009) được đưa vào Global search; 11 câu còn lại
chạy Local. Ngược lại, 1 câu multi-hop (m028) bị đưa vào Global.
- Nguyên nhân: prompt phân tích câu hỏi định nghĩa GLOBAL là câu về "xu hướng / tổng quan / chủ đề chính của cả kho".
  gpt-4o-mini hiểu hẹp định nghĩa này, nên xếp các câu tổng hợp như "những bộ dữ liệu nào được các nghiên cứu trong
  kho sử dụng" vào LOCAL. (Luật từ khoá `GLOBAL_HINTS` chỉ dùng khi LLM lỗi; ở lượt này nó không tham gia.)
- Hệ quả: dòng "GraphRAG – global" trong bảng chủ yếu đo Local search.
- Ví dụ khi được định tuyến đúng: ở g002 ("các phương pháp thay đổi thế nào theo thời gian"), Naive và Re-ranking
  đều từ chối trả lời. GraphRAG Global đưa ra câu trả lời một phần (từ word2vec/GloVe sang CNN, BERT, mBERT), dù tự
  nhận là thiếu thông tin về mốc thời gian.
- Mục 5.5 sửa lỗi này và chạy lại. Kết quả: định tuyến đúng hơn (9–11/13), nhưng Global search lại cho câu trả lời
  kém hơn Local trên chính các câu global. Lỗi này vì vậy không phải lý do khiến GraphRAG thua ở câu global.

**Ca 2 — E1 + E4, nối vào thực thể chung chung làm loãng ngữ cảnh (m001).** Câu hỏi về các vai trò của Nguyễn Lê
Minh trong các luận án. Naive và Re-ranking trả lời đúng hai vai trò (hướng dẫn luận án của Nguyễn Thị Xuân Hương,
phản biện luận án của Trần Trung). GraphRAG có đủ các chunk đó nhưng đặt trước chúng 15 dòng quan hệ nhiễu như
"luận án tiến sĩ --(giải quyết)--> tóm tắt văn bản" và "Nguyễn Lê Minh --(tác giả của)--> tài liệu này". Kết quả là
câu trả lời sai: "là tác giả của tài liệu này". Nguyên nhân: bước phân tích câu hỏi lấy cả từ chung ("luận án tiến
sĩ", "tài liệu") làm thực thể xuất phát. Bước trích xuất cũng tạo nút rác ("tài liệu này"). Các nút chung có ít hơn
50 cạnh nên ngưỡng chặn hub không loại được.

**Ca 3 — đồ thị giúp tìm đúng tài liệu nhưng câu trả lời vẫn kém (m003).** "Lê Thanh Hương là tác giả của những
nghiên cứu nào?" Naive không lấy được bài nào của tác giả này nên trả lời "không tìm thấy". GraphRAG nối được thực
thể "Lê Thanh Hương" và kéo thêm tt02 (cú pháp LPCFG) và ne06 (lan truyền nhãn), nhưng câu trả lời lại ghép từ các
đường quan hệ thành "tác giả của phân tích cú pháp, bài báo, học có giám sát". Re-ranking tìm được tm01 và ne06 và trả
lời mạch lạc hơn, dù vẫn thiếu.

**Ca 4 — E6, ngữ cảnh có đáp án nhưng LLM không dùng (m027).** Câu hỏi: công trình năm 2012 "Một giải pháp tóm tắt
văn bản tiếng Việt tự động" được tài liệu nào nhắc lại, và kết quả so với phương pháp mới ra sao. Ngữ cảnh GraphRAG
có đúng đoạn "So sánh với mô hình cải tiến đã được công bố" của luận án Lê Ngọc Thắng, ở vị trí 18/25. Dù vậy
GraphRAG vẫn trả lời là kết quả so sánh "không được đề cập", trong khi Naive trả lời được. Đứng trước đoạn đó là các
dòng quan hệ trích sai, như "Một giải pháp … --(tác giả của)--> Hội thảo quốc gia lần thứ XV" và "Hội thảo quốc gia
lần thứ XV --(thuộc về)--> VNNEWS.25".

Xét toàn bộ: GraphRAG có 7 câu từ chối dù ngữ cảnh chứa ≥ 50% cụm bằng chứng, nhiều hơn Naive (5) và Re-ranking (2).
Giả thuyết: 24 đoạn ngữ cảnh, mở đầu bằng 15 dòng quan hệ, khiến LLM khó thấy đoạn chứa đáp án.

**Ca 5 — bảng trong PDF bị dàn phẳng (s007).** Câu hỏi về cấu hình đạt điểm Smatch cao nhất trong luận án Hà Mỹ
Linh; đáp án là Gemini 5-shot, 57,72%. Cả ba phương pháp đều lấy được trang chứa Bảng 3.4. Nhưng Naive và
Re-ranking trả lời sai là "ViBART, 55,90%", còn GraphRAG từ chối. Nguyên nhân: khi trích chữ từ PDF, bảng bị dàn
thành một dòng ("STT Mô hình Prompt …") và mất cấu trúc hàng – cột, nên LLM đọc nhầm hàng. Đây là lỗi ở khâu chuẩn bị
dữ liệu, không phải ở bước truy hồi.

**Ca 6 — Re-ranking làm mất độ đa dạng tài liệu (m019).** Câu hỏi về LDA trong *hai* nghiên cứu (ne06 và pl02).
Vector search có 1 chunk của ne06 trong top-5. Cross-encoder đẩy cả 5 vị trí cho pl02, nên mất hẳn ne06 và câu trả lời
chỉ nêu một nghiên cứu. Đây là điểm yếu chung của re-ranking theo từng chunk với câu multi-hop.

**Ca 7 — Hai cấu hình trả lời khác nhau (m041).** Câu hỏi bắc cầu qua nền tảng GATE: hệ thống nhận dạng thực thể *khác* cũng
xây trên GATE đạt độ đo F bao nhiêu. GraphRAG xuất phát từ cả "bài báo" và trả lời nhầm số của một hệ thống khác (84,8%
trên 300 bài). Biến thể không xuất phát từ "bài báo" và trả lời đúng 80,64% trên 50 bài báo.

**Ca 8 — Re-ranking gom được hai tài liệu (m043).** Câu hỏi cần số ngôn ngữ của mBERT từ một bài và số chiều, số tham số
từ bài khác. Naive trả lời thiếu, GraphRAG từ chối vì ngữ cảnh không chứa bằng chứng nào. Re-ranking kéo được cả hai
đoạn vào top-5 và trả lời đủ (104 ngôn ngữ, 768 chiều, 110 triệu tham số). Câu đa bước không nhất thiết cần đồ thị: nếu
cả hai đoạn đã nằm trong top-50 thì chỉ cần chọn đúng.

**Tóm lại hai chiều.** GraphRAG thắng ở việc *tìm* đúng tài liệu qua thực thể (m003, m021), và ở vài câu tổng hợp mà
cách khác từ chối (g001, g002, g010 khi chạy Global). GraphRAG thua khi nhiễu từ đồ thị lấn át chunk đúng (m001, m003,
m027). Nhìn chung trên 13 câu global, Global search kém hơn Local vì chọn nhầm cụm (mục 5.5).
Re-ranking là cải tiến ổn định nhất về truy hồi, nhưng chậm trên CPU và có thể mất đa dạng tài liệu (m019).

## 7. Kết luận

**(i) GraphRAG cải thiện bao nhiêu?** Trong cấu hình và kho tài liệu này, **không cải thiện so với Naive RAG**.
- Điểm người chấm: Re-ranking 0,506, Naive 0,384, GraphRAG 0,359 (mục 5.4). GraphRAG − Naive là −0,025 (p = 0,41).
- Ở câu multi-hop, GraphRAG cũng không hơn Naive (0,215 so với 0,274; p = 0,26).
- Re-ranking là phương pháp duy nhất trong ba hệ thống tốt hơn Naive một cách có ý nghĩa (+0,122; p < 0,001).
- Các thí nghiệm ở mục 5.7 cho thấy những khác biệt sau.
  - Không thể quy chênh lệch điểm (+0,055, p = 0,088) cho bộ lọc vì prompt định tuyến cũng thay đổi.
  - Naive RAG 12 đoạn chưa được chấm câu trả lời. Chỉ có thể so sánh khả năng truy hồi bằng chứng.
  - Đồ thị chỉ bổ sung ít bằng chứng mà top-50 chưa có, và reranker hiếm khi chọn các đoạn đó.
- Global search chưa mang lại lợi ích; nút thắt là bước chọn 5 cụm theo cosine (mục 5.5).

**(ii) Độ đo nào phản ánh trung thực chất lượng?** Điểm người chấm vẫn là mốc cần có. Trong các độ đo tự động:
- Faithfulness và Answer Relevancy chủ yếu đo tỉ lệ từ chối. Bỏ câu từ chối thì tương quan với người chấm chỉ còn 0,07 và
  0,09.
- Context Recall giữ được tương quan 0,34. Nếu chỉ dùng một độ đo RAGAS thì nên dùng độ đo này, đọc cùng tỉ lệ từ chối.
- "Có ít nhất một nguồn đúng" thiên vị phương pháp lấy nhiều ngữ cảnh. Context Precision phụ thuộc định dạng ngữ cảnh, không so được
  giữa các pipeline khác nhau.
- LLM chấm thay người xếp đúng thứ hạng nhưng chấm dễ hơn người.

**(iii) Đánh đổi.** GraphRAG tốn thêm ~68 phút và 1.068 lượt gọi LLM để dựng đồ thị, và trả lời chậm hơn Naive ~1,5 s mỗi
câu (Global ~15 s). Re-ranking không tốn bước dựng, nhưng chậm ~43 s mỗi câu trên CPU. Bản Re-ranking 30 ứng viên cho điểm
ngang bản 50 ứng viên (0,509 so với 0,506), nên có thể giảm khoảng 40% số cặp phải chấm.

**Khuyến nghị.** Với kho tài liệu nhỏ như ở đây, nên bắt đầu bằng RAG + Re-ranking. Đồ thị có thể hữu ích hơn khi kho lớn và tìm kiếm vector bỏ sót bằng chứng. Đây là giả thuyết chưa được kiểm chứng theo quy mô kho.

**Hạn chế.**
- Kho tài liệu nhỏ (28 tài liệu, một lĩnh vực), nên kết luận về GraphRAG không suy rộng cho kho lớn.
- Độ đồng thuận giữa người chấm thấp đến trung bình (kappa 0,355), và có vài dòng chấm chưa nhất quán (m018, s006). Người
  chấm là thành viên nhóm, dù tên phương pháp đã được giấu.
- Câu global chỉ có 7 câu được chấm, không đủ để kết luận riêng.
- 30 câu multi-hop mới do AI soạn rồi nhóm kiểm tra, có thể khác câu hỏi của người dùng thật.
- Bộ nhãn chuẩn của đồ thị do AI gán nháp rồi nhóm duyệt, nên có thể nghiêng về đồ thị LLM (mục 5.6).
- LLM giám khảo RAGAS cùng model với LLM trả lời (gpt-4o-mini). RAGAS chỉ có trên 86 câu.
- Không có tập phát triển riêng. Việc đổi prompt định tuyến giữa các lượt chạy khiến nhóm không tách được tác động của lọc từ chung. Một số đoạn bị cắt giữa câu, lỗi phông chữ hoặc chứa mục lục. Các tên khác nhau của cùng thực thể chưa được hợp nhất đầy đủ, làm phân tán bằng chứng. Global chỉ xét 5/225 cụm ở một tầng. Trong 13 câu tổng quan, chỉ 8 câu có nguồn và 1 câu có cụm từ bằng chứng. Cụm từ quá ngắn có thể khớp ngẫu nhiên.
- Mỗi câu chạy một lần, chưa đo độ dao động giữa các lần. Prompt định tuyến mới (mục 5.5) được chỉnh sau khi xem lỗi trên
  chính bộ câu hỏi đánh giá.
- Đồ thị còn nhiễu: ngày tháng gán nhãn CONCEPT, một số quan hệ ngược chiều; tài liệu tham khảo của tq01 và tt03 chưa cắt
  hết, sinh ra các cụm như "Chinese FrameNet", "Tesnière".

**Hướng phát triển.**
- Mở rộng kho tài liệu rồi đo lại, để kiểm tra liệu lợi ích của đồ thị có thay đổi theo quy mô.
- Nâng chất lượng trích xuất quan hệ trước khi đưa quan hệ vào ngữ cảnh.
- Global search: map trên toàn bộ cụm ở một cấp như GraphRAG gốc; lọc cụm sinh ra từ danh mục tài liệu tham khảo.
- Reranker có xét đa dạng tài liệu, để tránh mất nguồn thứ hai ở câu multi-hop (Ca 6).
- Hybrid search (BM25 + vector), fine-tune embedding cho tiếng Việt.

## 8. Khai báo sử dụng AI

| Công việc | AI làm | Nhóm làm |
|---|---|---|
| Bộ câu hỏi | Soạn 30 câu multi-hop mới; rà lượt đầu 100 câu cũ với PDF | Kiểm tra lại câu hỏi và kết quả rà |
| Thí nghiệm mục 5.7 | Viết code, chạy | Đề xuất ba hướng: lọc từ chung, so ngân sách ngữ cảnh, đồ thị đưa ứng viên cho reranker |
| Chấm câu trả lời | Chấm thử 100 câu đợt 1 (chỉ dùng để đối chiếu) | Chấm mù 74 câu dùng cho kết luận |
| Nhãn đồ thị mục 5.6 | Hai tác tử gán nháp, AI phân xử chỗ bất đồng | Duyệt, bỏ 10 tên riêng chỉ là bối cảnh |
| Báo cáo | Tính số liệu, soạn bản nháp | Đọc, kiểm tra và chịu trách nhiệm nội dung |

Công cụ dùng: Claude Code (Anthropic). gpt-4o-mini (OpenAI) là thành phần của các hệ thống được đánh giá.

## Tài liệu tham khảo

- BAAI. (2024). *bge-reranker-v2-m3* [Mô hình]. Hugging Face. https://huggingface.co/BAAI/bge-reranker-v2-m3
- Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of communities in large
  networks. *Journal of Statistical Mechanics: Theory and Experiment*, 2008(10), P10008.
  https://doi.org/10.1088/1742-5468/2008/10/P10008
- Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). M3-Embedding: Multi-Linguality,
  Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. In *Findings of the
  Association for Computational Linguistics: ACL 2024* (pp. 2318–2335).
  https://doi.org/10.18653/v1/2024.findings-acl.137
- Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., & Larson, J. (2024). From Local to
  Global: A Graph RAG Approach to Query-Focused Summarization. *arXiv preprint arXiv:2404.16130v1*.
  https://arxiv.org/abs/2404.16130v1
- Es, S., James, J., Espinosa Anke, L., & Schockaert, S. (2024). RAGAs: Automated Evaluation of Retrieval Augmented
  Generation. In *Proceedings of the 18th Conference of the European Chapter of the Association for Computational
  Linguistics: System Demonstrations* (pp. 150–158). https://doi.org/10.18653/v1/2024.eacl-demo.16
- Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs. *IEEE Transactions on Big
  Data*, 7(3), 535–547. https://arxiv.org/abs/1702.08734
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.,
  Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
  In *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. https://arxiv.org/abs/2005.11401
- Nguyen, D. Q., & Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. In *Findings of the
  Association for Computational Linguistics: EMNLP 2020* (pp. 1037–1042).
  https://doi.org/10.18653/v1/2020.findings-emnlp.92
- Nogueira, R., & Cho, K. (2019). Passage Re-ranking with BERT. *arXiv preprint arXiv:1901.04085*.
  https://arxiv.org/abs/1901.04085
- OpenAI. (2024, 18 tháng 7). *GPT-4o mini: Advancing cost-efficient intelligence*.
  https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/
- Phan, L., Tran, H., Nguyen, H., & Trinh, T. H. (2022). ViT5: Pretrained Text-to-Text Transformer for Vietnamese
  Language Generation. In *Proceedings of the 2022 Conference of the North American Chapter of the Association for
  Computational Linguistics: Human Language Technologies: Student Research Workshop* (pp. 136–142).
  https://doi.org/10.18653/v1/2022.naacl-srw.18
- Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden: guaranteeing well-connected
  communities. *Scientific Reports*, 9, 5233. https://doi.org/10.1038/s41598-019-41695-z
- Tran, N. L., Le, D., & Nguyen, D. Q. (2022). BARTpho: Pre-trained Sequence-to-Sequence Models for Vietnamese. In
  *Proceedings of Interspeech 2022* (pp. 1751–1755). https://doi.org/10.21437/Interspeech.2022-10177

## Phụ lục
- Prompt trích xuất (`src/graph/extract.py`), prompt trả lời (`src/pipelines/base.py`).
- Hướng dẫn chạy lại toàn bộ (README). Bảng tổng hợp 130 câu: `results/bo_130/summary.md`; các bản thí nghiệm:
  `results/thi_nghiem/summary.md`; điểm chấm tay: `results/thi_nghiem/cham_4_nguoi/ket_qua_cham.md`.
- Chạy lại thí nghiệm mục 5.5 (cần prompt định tuyến mới trong `src/pipelines/graph_rag.py`):

  ```bash
  python -m src.cli --results-dir results/global_rerun/auto evaluate --methods graph --ragas --ids g001,g002,g003,g004,g005,g006,g007,g008,g009,g010,g011,g012,g013,s044,s058
  GRAPH_SEARCH_MODE=global python -m src.cli --results-dir results/global_rerun/forced evaluate --methods graph --ragas --ids g001,g002,g003,g004,g005,g006,g007,g008,g009,g010,g011,g012,g013
  ```
- Mục 5.4 và 5.7 (ghép điểm chấm tay; đo tập ứng viên; chạy các bản thí nghiệm):

  ```bash
  python -m src.evaluation.team_grading
  python -m src.cli pool-check
  python -m src.cli --results-dir results/tu_chay evaluate --methods naive12,graph_loc,rerank30,graph30,graph30_facts,graph60
  ```
- Mục 5.6 (đồ thị luật và chấm đồ thị bằng bộ nhãn chuẩn):

  ```bash
  python -m src.cli build-graph --extractor rules
  python -m src.cli kg-sample
  python -m src.cli kg-eval
  ```

## Đồ thị ngoại tuyến và đánh giá bổ sung

- [Dựng và xem đồ thị ngoại tuyến](KG_OFFLINE.md) và [hướng dẫn tái lập](TAI_LAP.md).
- [Mục 16](MUC16_NGOAI_KHO.md) kiểm tra từ chối trên 18 câu ngoài kho, tách riêng khỏi 130 câu chính.
- [Mục 17](MUC17_TOKEN_F1.md) trình bày Token-F1 và chấm mù lịch sử. Các bảng 100 câu dùng bộ đáp án khác với bộ chính. Naive mặc định lấy 30 đoạn.
