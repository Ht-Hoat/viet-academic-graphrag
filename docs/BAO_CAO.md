# Báo cáo: Naive RAG, RAG + Re-ranking và GraphRAG trên tài liệu học thuật NLP tiếng Việt

> Báo cáo lịch sử dùng Naive k=5. Mặc định hiện tại là k=30. Xem [Mục 17](MUC17_TOKEN_F1.md) để đối chiếu hai cấu hình.

> **Trạng thái (18/11/2026).** Số liệu mục 5.1–5.5 lấy từ lần chạy đầy đủ đầu tiên (`python -m src.cli evaluate`,
> sau đó `python -m src.cli summarize --ragas`). 

## 1. Mở đầu

Các hệ thống hỏi–đáp dùng mô hình ngôn ngữ lớn (LLM) có thể trả lời trôi chảy nhưng vẫn đưa ra thông tin không được tài liệu hỗ trợ; tri thức lưu trong tham số cũng không tự cập nhật theo một bộ tài liệu chuyên biệt. Retrieval-Augmented Generation (RAG) xử lý bài toán này bằng cách truy hồi đoạn văn từ nguồn ngoài và đưa đoạn đó vào ngữ cảnh sinh câu trả lời (Lewis và cộng sự, 2020). Truy hồi các đoạn gần nhau về ngữ nghĩa chưa chắc đáp ứng câu hỏi cần nối nhiều nguồn hoặc tổng hợp chủ đề trên toàn kho. Re-ranking có thể cải thiện thứ tự các đoạn ứng viên (Nogueira và Cho, 2019). Công trình của Edge và cộng sự (2024) tập trung vào tổng hợp truy vấn toàn cục (global query-focused summarization) bằng đồ thị tri thức và tóm tắt cộng đồng. Trong đề tài này, truy vấn local theo thực thể/đường quan hệ và đánh giá câu hỏi multi-hop là lựa chọn thiết kế và phạm vi đánh giá; kết quả của Edge và cộng sự không được dùng làm bằng chứng cho hiệu quả của hai phần đó.

Đề tài xây dựng và so sánh ba cấu hình hỏi–đáp trên kho 28 tài liệu học thuật tiếng Việt về xử lý ngôn ngữ tự nhiên: Naive RAG làm đường cơ sở, RAG + Re-ranking và GraphRAG. Mục tiêu là đo chất lượng câu trả lời, khả năng tìm đúng bằng chứng và các đại lượng tài nguyên thực thi có dữ liệu: thời gian dựng được ghi nhận, số lượt gọi LLM, độ trễ truy vấn trên CPU và kích thước ngữ cảnh. Nghiên cứu không đo trực tiếp chi phí tiền/token hay độ phức tạp vận hành. Bộ đánh giá gồm 100 câu hỏi bản nháp do AI soạn; trong data/eval/ra_soat_cau_hoi.csv hiện có ghi nhận rà soát ở 3/100 dòng. Thí nghiệm dùng các thành phần mô hình có sẵn, không huấn luyện tinh chỉnh; phạm vi kết luận giới hạn ở kho và bộ câu hỏi này.

Báo cáo tập trung trả lời ba câu hỏi nghiên cứu. **RQ1 — Chất lượng:** GraphRAG có cải thiện độ đúng của câu trả lời so với Naive RAG và RAG + Re-ranking không, đặc biệt trên nhóm câu hỏi multi-hop và global trong bộ đánh giá của đề tài? Đây là các nhóm câu hỏi được thiết kế để đánh giá trong nghiên cứu, không phải kết luận rút ra từ thí nghiệm của Edge và cộng sự. **RQ2 — Đánh giá:** Các độ đo tự động về truy hồi và sinh câu trả lời phản ánh kết quả chấm mù ba mức đến đâu, và độ đo nào hữu ích nhất khi xét cả câu trả lời từ chối? Câu trả lời được chấm bởi tác tử AI trong chế độ mù theo ba mức đúng, một phần, sai; repo chưa ghi nhận người chấm thứ hai hay số đo đồng thuận giữa người chấm. **RQ3 — Đánh đổi:** Chất lượng của ba cấu hình đi kèm thời gian dựng được ghi nhận, số lượt gọi LLM, độ trễ truy vấn trên CPU và kích thước ngữ cảnh như thế nào? Chi phí tiền/token và độ phức tạp vận hành không được đo định lượng trực tiếp.

## 2. Tổng quan

RAG kết hợp bộ nhớ tham số của mô hình sinh với bộ nhớ ngoài có thể truy hồi. Trong cấu hình cơ bản, truy hồi vector dày (dense retrieval) chọn các đoạn liên quan đến câu hỏi rồi mô hình sinh tạo câu trả lời có căn cứ trên những đoạn đó (Lewis và cộng sự, 2020). Cách làm này phù hợp khi bằng chứng nằm trong một vài vùng văn bản cục bộ, nhưng việc lấy các đoạn độc lập có thể bỏ sót mối nối giữa tài liệu hoặc không đại diện cho câu hỏi cần tổng hợp toàn kho. Trong đề tài, Naive RAG là mốc so sánh cho hai hướng mở rộng.

Một hướng mở rộng là truy hồi hai tầng: bộ mã hóa truy hồi nhanh lấy tập ứng viên rộng, sau đó cross-encoder chấm trực tiếp từng cặp câu hỏi–đoạn văn để sắp xếp lại. Nogueira và Cho (2019) trình bày cách dùng BERT cho passage re-ranking; kiến trúc này cho phép mô hình đối chiếu nội dung câu hỏi và đoạn văn trong cùng một lần chấm, đổi lại chi phí tính toán cao hơn truy hồi vector đơn thuần. Thí nghiệm dùng bge-m3 cho embedding đa ngữ và bge-reranker-v2-m3 cho bước chấm lại (BAAI, 2024). Chen và cộng sự (2024) mô tả M3-Embedding là mô hình hỗ trợ truy hồi trên hơn 100 ngôn ngữ; đặc tính đa ngữ này gắn với BGE-M3.

Công trình GraphRAG của Edge và cộng sự (2024) trình bày hướng global query-focused summarization trên đồ thị tri thức và tóm tắt cộng đồng. Trong đề tài, hệ thống còn cài đặt truy vấn local theo thực thể/đường quan hệ và dùng câu hỏi multi-hop để đánh giá; đây là lựa chọn của repo, không phải phạm vi thực nghiệm được quy cho Edge và cộng sự. Repo dùng Leiden một tầng để phân cụm cộng đồng; thuật toán Leiden được đề xuất nhằm tạo các cộng đồng liên thông tốt hơn so với Louvain (Traag và cộng sự, 2019). Hiệu quả cấu hình phụ thuộc vào chất lượng thực thể, quan hệ, phân cụm và cách chọn ngữ cảnh.

Đánh giá RAG cần xem xét độ liên quan của ngữ cảnh truy hồi, mức độ câu trả lời được ngữ cảnh hỗ trợ và chất lượng câu trả lời. Bài RAGAs giới thiệu khuôn khổ đánh giá không cần đáp án tham chiếu (reference-free) (Es và cộng sự, 2024). Trong repo, Faithfulness và ResponseRelevancy không dùng đáp án tham chiếu; ResponseRelevancy còn dùng embedding bge-m3. Ngược lại, LLMContextPrecisionWithReference và LLMContextRecall dùng trường reference được nạp từ ground_truth trong src/evaluation/ragas_eval.py. LLM giám khảo được cấu hình là gpt-4o-mini, cũng là mô hình sinh câu trả lời trong lần chạy được báo cáo. Kết quả RAGAs được đối chiếu riêng với chấm câu trả lời mù ba mức do tác tử AI thực hiện; repo ghi nhận 40 dòng ca khó cần xem lại, nhưng không ghi nhận người chấm thứ hai hay hệ số đồng thuận.

Việc gán nhãn câu hỏi và đồ thị tri thức là hai quy trình khác với chấm câu trả lời. Bộ 100 câu hỏi là bản nháp do AI soạn, và file rà soát hiện mới có ghi nhận cho 3/100 câu. Với nhãn đồ thị, hai tác tử AI gán nhãn độc lập trên 29 đoạn; Claude phân xử 83 bất đồng, sau đó nhóm duyệt đối chiếu theo tài liệu. Bản chuẩn cuối gồm 195 thực thể và 115 quan hệ. Các vai trò và số liệu này được nêu riêng để không nhập nhằng giữa việc soạn/rà câu hỏi, chấm câu trả lời và lập nhãn chuẩn cho đồ thị.

Trong bối cảnh tiếng Việt, PhoBERT là mô hình ngôn ngữ tiền huấn luyện đơn ngữ được đánh giá trên một số tác vụ NLP tiếng Việt (Nguyen và Nguyen, 2020); ViT5 và BARTpho hướng đến sinh văn bản tiếng Việt, bao gồm tóm tắt (Phan và cộng sự, 2022; Tran và cộng sự, 2022). Các công trình này cho thấy sự phát triển của mô hình tiếng Việt, nhưng không trực tiếp giải quyết câu hỏi truy hồi và tổng hợp trên kho tài liệu học thuật của đề tài. Vì vậy, nghiên cứu tập trung vào cấu hình RAG/GraphRAG và dùng embedding đa ngữ cho truy hồi, thay vì fine-tune một mô hình ngôn ngữ tiếng Việt.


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
`data/eval/questions.json` — 100 câu: 58 single-hop (2–3 câu mỗi tài liệu), 29 multi-hop (nối hai tài liệu qua
một người, công cụ, bộ dữ liệu hoặc phương pháp chung), 13 global (hỏi về cả kho). 95 câu có nguồn (tài liệu + số
trang PDF), 88 câu có cụm từ bằng chứng (58 single-hop, 29 multi-hop, 1 global). 24 câu dự phòng ở
`data/eval/questions_reserve.json`.


## 4. Phương pháp

Cả ba phương pháp đều theo khuôn mẫu RAG (Retrieval-Augmented Generation, Lewis và cộng sự, 2020). Nếu để LLM trả
lời chỉ bằng tri thức đã học trong tham số, mô hình dễ bịa và không biết các tài liệu mới. RAG khắc phục bằng cách
**truy hồi** các đoạn văn liên quan trong kho tài liệu, đưa chúng vào prompt, rồi để LLM **sinh** câu trả lời dựa
trên các đoạn đó. Mỗi hệ thống có hai luồng:
- **Offline (lập chỉ mục, chạy một lần):** làm sạch PDF → chia đoạn → tạo embedding → lưu chỉ mục vector. Riêng
  GraphRAG còn dựng đồ thị tri thức, chia cụm và tóm tắt từng cụm.
- **Online (mỗi câu hỏi):** lấy ngữ cảnh → ghép prompt → LLM sinh câu trả lời kèm trích dẫn.

Để so sánh công bằng, ba pipeline dùng chung chunk, mô hình embedding, chỉ mục vector, LLM (gpt-4o-mini; OpenAI, 2024)
và prompt sinh câu trả lời; Naive RAG và RAG + Re-ranking cùng đưa đúng 5 đoạn cho LLM. Chỉ **bước lấy ngữ cảnh** khác
nhau. Prompt chung yêu cầu LLM chỉ dùng thông tin trong ngữ cảnh, ghi số trích đoạn sau mỗi ý ([1], [2][3]), và khi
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

### 4.3. GraphRAG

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

Bảng đầy đủ: `results/summary.md`. Mỗi phương pháp chạy 100 câu, không lượt nào lỗi.

| Phương pháp | Đúng nguồn (95 câu) | Có bằng chứng (88 câu) | Từ chối trả lời | Latency TB | Latency trung vị |
|---|---|---|---|---|---|
| Naive RAG | 0.800 | 0.496 | 20/100 | 2.0 s | 1.7 s |
| RAG + Re-ranking | **0.853** | **0.603** | **9/100** | 45.1 s | 43.4 s |
| GraphRAG | 0.842 | 0.514 | 18/100 | 9.4 s (3.5 s nếu bỏ 2 lượt khởi tạo) | 3.2 s |

Theo loại câu hỏi:

| Loại câu | Số câu | Naive (nguồn / bằng chứng) | Re-ranking | GraphRAG |
|---|---|---|---|---|
| single-hop | 58 | 0.759 / 0.483 | **0.828 / 0.621** | 0.793 / 0.500 |
| multi-hop | 29 | 0.862 / 0.506 | 0.897 / **0.555** | **0.931** / 0.526 |
| global | 13 (8 câu có nguồn, 1 câu có bằng chứng) | 0.875 / 1.000 | 0.875 / 1.000 | 0.875 / 1.000 |

"Từ chối trả lời" là số câu trả lời đúng nguyên mẫu "Tôi không tìm thấy thông tin liên quan trong tài liệu." Theo
loại câu (single / multi / global): Naive 8 / 8 / 4, Re-ranking 4 / 3 / 2, GraphRAG 8 / 7 / 3. Nếu tính cả các câu
trả lời một phần có nói "không được đề cập / không có thông tin", con số là 23 / 11 / 25.

Cách đọc bảng:
- **Chênh lệch nhỏ so với cỡ mẫu.** Với 29 câu multi-hop, 0,931 so với 0,862 là chênh **2 câu**. So từng câu về
  "đúng nguồn": GraphRAG hơn Naive 4 câu (s009, s017, m003, m021), không thua câu nào; Re-ranking hơn Naive 7 câu,
  thua 2 câu (m019, g003).
- **"Đúng nguồn" có lợi sẵn cho GraphRAG.** Local search lấy top-5 của vector search **cộng thêm** chunk và đường đi
  từ đồ thị, nên tập ngữ cảnh chứa sẵn tập của Naive. Trung bình GraphRAG đưa cho LLM 24 đoạn ngữ cảnh / 5.660 ký
  tự, gấp khoảng 2,7 lần Naive và Re-ranking (5 đoạn / ~2.100 ký tự). Vì vậy GraphRAG "không thua câu nào" là do
  thiết kế, chưa nói được chất lượng câu trả lời tốt hơn.
- **Dòng global gần như không phân biệt được ba phương pháp** bằng hai độ đo này (chỉ 8 câu có nguồn, 1 câu có bằng
  chứng). Phải dựa vào RAGAS và chấm tay.
- **Độ trễ:** Re-ranking chậm vì cross-encoder chấm 50 cặp (câu hỏi, chunk) trên CPU, mất trung bình 43 s mỗi câu.
  Trên GPU bước này sẽ nhanh hơn nhiều, nhưng thí nghiệm này không đo. GraphRAG Local mất ~3,3 s (1,3 s gọi LLM phân
  tích câu hỏi + duyệt đồ thị + 1,8 s sinh câu trả lời). Global search mất ~15 s vì map-reduce trên 5 cụm. Hai lượt
  chậm bất thường (454 s ở s022, 143 s ở m028) là bước tạo embedding cho tên thực thể / tóm tắt cụm ở lần đầu.

### 5.3. Điểm RAGAS (LLM giám khảo)

Lệnh `python -m src.cli summarize --ragas` (RAGAS 0.3.9, giám khảo gpt-4o-mini, 4 luồng song song) chấm 1.200 lượt
(300 câu trả lời × 4 độ đo) trong khoảng 35 phút, không lượt nào lỗi.

| Phương pháp | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---|---|---|
| Naive RAG | 0.653 | 0.544 | 0.880 | 0.527 |
| RAG + Re-ranking | **0.745** | **0.621** | **0.928** | 0.514 |
| GraphRAG | 0.662 | 0.524 | 0.423 | **0.571** |

Theo loại câu (Faithfulness / Answer Relevancy / Context Precision / Context Recall):

| Loại câu | Naive RAG | RAG + Re-ranking | GraphRAG |
|---|---|---|---|
| single-hop (58) | 0.725 / 0.596 / 0.865 / 0.575 | 0.782 / 0.663 / 0.914 / 0.596 | 0.711 / 0.579 / 0.303 / 0.632 |
| multi-hop (29) | 0.521 / 0.478 / 0.896 / 0.414 | 0.659 / 0.573 / 0.947 / 0.394 | 0.581 / 0.443 / 0.532 / 0.463 |
| global (13) | 0.630 / 0.463 / 0.913 / 0.564 | 0.773 / 0.544 / 0.945 / 0.412 | 0.628 / 0.460 / 0.717 / 0.539 |

Cách đọc:
- **Câu từ chối kéo Faithfulness và Answer Relevancy về 0.** RAGAS chấm câu "Tôi không tìm thấy thông tin…" 0 điểm ở
  cả hai độ đo, dù từ chối không phải là bịa. Nếu bỏ các câu từ chối, ba phương pháp gần như ngang nhau:

  | Phương pháp (số câu còn lại) | Faithfulness | Answer Relevancy |
  |---|---|---|
  | Naive RAG (80) | 0.817 | 0.680 |
  | RAG + Re-ranking (91) | 0.819 | 0.683 |
  | GraphRAG (82) | 0.808 | 0.639 |

  Vậy phần lớn khoảng cách ở hai độ đo này đến từ **số câu từ chối** (20 / 9 / 18), không phải từ mức độ bịa.
- **Context Precision của GraphRAG thấp (0,423) một phần do cách tính.** Giám khảo chấm từng đoạn ngữ cảnh có hữu ích
  không, và phạt khi đoạn hữu ích đứng sau. Ngữ cảnh GraphRAG mở đầu bằng ~15 dòng quan hệ ngắn, nên bị phạt nặng.
  Con số này đồng thời phản ánh đúng vấn đề nhiễu ở Ca 2 và Ca 4. Do định dạng ngữ cảnh khác nhau, không nên so trực
  tiếp độ đo này giữa GraphRAG và hai phương pháp còn lại.
- **Context Recall: GraphRAG cao nhất** (0,571 chung; 0,463 ở multi-hop, so với 0,414 của Naive và 0,394 của
  Re-ranking). Điều này khớp với việc GraphRAG lấy nhiều ngữ cảnh hơn. Re-ranking có recall thấp hơn Naive ở
  multi-hop và global, khớp với Ca 6 (mất đa dạng tài liệu).
- **3 câu chạy Global search** (g002, g009, m028) có Faithfulness 0,472, Answer Relevancy 0,218, Context Recall 0,083.
  Mẫu quá nhỏ để kết luận, nhưng cho thấy tóm tắt cụm thiếu chi tiết mà đáp án chuẩn đòi hỏi. Mục 5.5 kiểm tra lại
  điều này trên cả 13 câu global.

### 5.4. Chấm tay và so sánh với RAGAS

**Cách chấm.** Mỗi câu trả lời được so với đáp án chuẩn và chấm 3 mức: **đúng = 1**, **một phần = 0,5**, **sai = 0**.
- **đúng**: có đủ ý chính và không có thông tin sai.
- **một phần**: thiếu ý quan trọng, hoặc multi-hop chỉ đúng một bước.
- **sai**: sai ý chính, bịa, lạc đề, hoặc từ chối trong khi tài liệu có đáp án.

Tiêu chí chi tiết ở `docs/HUONG_DAN.md` mục 6.

Để tránh thiên vị, file chấm (`python -m src.cli grade-blind`) thay tên phương pháp bằng A/B/C và xáo thứ tự riêng
cho từng câu hỏi. 

Câu s042 hỏi "điểm ROUGE" mà không nói là Precision hay F-score. Cả 3 câu trả lời lấy hàng Precision, trong khi đáp
án lấy F-score. Nhóm chấm `sai` cả 3 câu.

| Loại câu | Naive RAG | RAG + Re-ranking | GraphRAG |
|---|---|---|---|
| single-hop (58) | 0.534 | **0.681** | 0.543 |
| multi-hop (29) | 0.328 | **0.431** | 0.310 |
| global (13) | 0.346 | **0.385** | 0.231 |
| **Tất cả (100)** | 0.450 | **0.570** | 0.435 |
| Số câu đúng / một phần / sai | 23 / 44 / 33 | 35 / 44 / 21 | 23 / 41 / 36 |

**Chênh lệch có ý nghĩa không?** Dùng kiểm định hoán vị theo cặp (cùng câu hỏi, đổi dấu ngẫu nhiên 20.000 lần) và
khoảng tin cậy bootstrap 95 % cho chênh lệch trung bình trên 100 câu:

| So sánh | Chênh lệch | KTC 95 % | p |
|---|---|---|---|
| Re-ranking − Naive | +0,120 | [+0,055; +0,185] | < 0,001 |
| GraphRAG − Naive | −0,015 | [−0,060; +0,030] | 0,65 |
| Re-ranking − GraphRAG | +0,135 | [+0,070; +0,195] | < 0,001 |

- **Chung cả bộ:** Re-ranking tốt hơn hai phương pháp còn lại một cách có ý nghĩa. GraphRAG và Naive **không khác
  nhau**.
- **Riêng câu multi-hop** (29 câu):
  - Re-ranking − Naive: +0,103 (p = 0,15);
  - GraphRAG − Naive: −0,017 (p = 1,0).

  Mẫu quá nhỏ để kết luận, nhưng không có dấu hiệu GraphRAG hơn Naive ở chính loại câu nó được kỳ vọng mạnh.
- **Không chỉ do câu từ chối.** Bỏ 47 câu từ chối (đều bị chấm `sai`), thứ tự vẫn giữ nguyên: Re-ranking 0,626 (91
  câu) > Naive 0,562 (80) > GraphRAG 0,530 (82).

**So với RAGAS.**
- **Thứ hạng ba phương pháp:**
  - Chấm tay: Re-ranking > Naive > GraphRAG.
  - Answer Relevancy: cùng thứ hạng.
  - Faithfulness: đặt GraphRAG trên Naive một chút (0,662 so với 0,653).
  - Context Recall: ngược hẳn. GraphRAG cao nhất, Re-ranking thấp nhất.
- **Theo từng câu trả lời** (tương quan Spearman giữa điểm chấm tay và từng độ đo RAGAS):

  | Độ đo RAGAS | Cả 300 câu | Bỏ 47 câu từ chối (253 câu) |
  |---|---|---|
  | Faithfulness | 0,44 | 0,13 |
  | Answer Relevancy | 0,39 | 0,09 |
  | Context Precision | 0,15 | 0,10 |
  | Context Recall | 0,41 | **0,43** |

Cách đọc:
- **Faithfulness và Answer Relevancy chủ yếu đang phát hiện câu từ chối.**
  - Tương quan với chấm tay khá ở cả bộ, nhưng gần như mất hẳn khi bỏ câu từ chối.
  - Faithfulness trung bình ở các câu chấm `một phần` và `đúng` gần như bằng nhau (0,818 so với 0,841). Độ đo này
    không phân biệt được câu trả lời thiếu ý với câu trả lời đủ ý. Điều đó hợp lý, vì Faithfulness đo "có bám ngữ
    cảnh không", không đo "có đúng và đủ không".
- **Context Recall bám chấm tay tốt nhất** và không phụ thuộc câu từ chối. Đây cũng là độ đo RAGAS duy nhất dùng đáp
  án chuẩn khi chấm.
  - Tuy vậy, nó đo ngữ cảnh chứ không đo câu trả lời. GraphRAG có Context Recall cao nhất nhưng điểm chấm tay thấp
    nhất.
  - Nghĩa là GraphRAG có lấy được thông tin, nhưng LLM không dùng được nó trong ngữ cảnh dài và nhiễu (Ca 2, Ca 4).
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

"Đúng nguồn" không có trong bảng vì cả năm cấu hình đều bằng nhau (0,875 trên 8 câu có nguồn), không phân biệt được.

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

### 5.6. Đánh giá đồ thị tri thức bằng nhãn người gán, so với đồ thị dựng không dùng LLM

**Mục đích.** Các mục trên chỉ đánh giá đồ thị gián tiếp, qua chất lượng hỏi–đáp, và phần lớn dùng LLM làm giám khảo
(RAGAS). Mục này đánh giá **trực tiếp** đồ thị bằng nhãn do nhóm tự gán, không dùng LLM ở bước chấm, và so đồ thị LLM
với một đồ thị đối chứng nhóm tự dựng **không dùng LLM**.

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
- Bản chuẩn: mỗi đoạn được gán nhãn hai lượt độc lập theo cùng hướng dẫn (`docs/HUONG_DAN_GAN_NHAN.md`). Độ đồng
  thuận giữa hai lượt: F1 thực thể 0,916 (tên + loại), F1 quan hệ 0,779 (đủ nhãn). Nhóm phân xử 83 chỗ bất đồng theo hướng dẫn thành bản chung: 205 thực thể, 119 quan hệ; từng chỗ
  ghi trong `data/eval/kg_gold/chung/can_duyet.csv` kèm đề xuất giữ / bỏ và lý do. Khi duyệt, nhóm bỏ thêm 9 tên riêng chỉ là bối cảnh (YouTube, trang báo nguồn dữ liệu, tên người ví dụ…), còn 195 thực thể, 115 quan hệ. Vì bản chuẩn do LLM soạn, kết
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
  nó đưa ra là đúng — phần thừa chủ yếu là danh từ chung ("đối tượng", "khái niệm", "tiếng Việt", "độ chính xác và
  tin cậy cao"). Luật đúng 52% nhưng chỉ bắt được 29%, hụt nhiều ở khái niệm và bài toán tiếng Việt nằm ngoài từ điển.
  Với tên mô hình / phương pháp (METHOD), cả hai đều tốt nhất (F1 0,76 và 0,67).
- **Quan hệ: cả hai đều kém, luật gần như không dùng được.** LLM đúng 11%, bắt được 19%: nhiều quan hệ có đầu mút là
  danh từ chung ("bài báo đề_xuất bộ dữ liệu") hoặc sai nhãn. Luật chỉ bắt được 2% vì văn bản hiếm khi viết đúng mẫu
  câu cố định; khi khớp mẫu thì có nhãn rõ đúng 25%.
- Kết quả này khớp với phân tích lỗi ở mục 6: nhiễu trong đồ thị LLM (thực thể chung chung, quan hệ trích sai) là
  nguyên nhân khiến GraphRAG lấy được ngữ cảnh nhưng trả lời không tốt hơn.

Hạn chế của phép chấm này:
- Mẫu nhỏ: 115 quan hệ chuẩn, nhiều loại quan hệ chỉ có 2–8 nhãn.
- Đồ thị LLM trích xuất theo đơn vị 1.500 ký tự; một quan hệ được nói ở chỗ khác trong cùng đơn vị nhưng có hai đầu
  mút cùng xuất hiện trong đoạn chấm vẫn bị tính cho đoạn đó, nên precision quan hệ của LLM có thể bị tính thấp hơn
  thực tế một chút.

## 6. Phân tích lỗi

Các ca dưới đây lấy từ `results/answers.jsonl`; mã lỗi theo bảng E1–E6 ở `docs/HUONG_DAN.md` mục 7.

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

**Tóm lại hai chiều.** GraphRAG thắng ở việc *tìm* đúng tài liệu qua thực thể (m003, m021), và ở vài câu tổng hợp mà
cách khác từ chối (g001, g002, g010 khi chạy Global). GraphRAG thua khi nhiễu từ đồ thị lấn át chunk đúng (m001, m003,
m027). Nhìn chung trên 13 câu global, Global search kém hơn Local vì chọn nhầm cụm (mục 5.5).
Re-ranking là cải tiến ổn định nhất về truy hồi, nhưng chậm trên CPU và có thể mất đa dạng tài liệu (m019).

## 7. Kết luận
Trả lời sơ bộ (sẽ cập nhật sau khi rà câu hỏi):
- **(i) GraphRAG cải thiện bao nhiêu?** Theo chấm tay, **không cải thiện**.
  - GraphRAG 0,435, Naive 0,450, Re-ranking 0,570 (mục 5.4).
  - Chênh lệch GraphRAG − Naive là −0,015, không có ý nghĩa thống kê (p = 0,65).
  - Ở câu multi-hop, GraphRAG cũng không hơn Naive (0,310 so với 0,328).
  - Re-ranking là phương pháp duy nhất tốt hơn Naive một cách có ý nghĩa (+0,120, p < 0,001).

  Về truy hồi, GraphRAG tìm đúng nguồn ở câu multi-hop tốt nhất (0,931, so với 0,862 của Naive và 0,897 của
  Re-ranking). Nhưng mức chênh chỉ 1–2 câu, và GraphRAG được nhiều ngữ cảnh hơn. Số câu từ chối trả lời gần như không
  giảm: GraphRAG 18, Naive 20, trong khi Re-ranking chỉ 9.
  - RAGAS: GraphRAG có Context Recall cao nhất (0,571, so với 0,527), nhưng Faithfulness (0,662 so với 0,653) và
    Answer Relevancy (0,524 so với 0,544) không hơn Naive.
  - Re-ranking dẫn đầu 3/4 độ đo RAGAS.
  - Trong cấu hình hiện tại, lợi ích của GraphRAG dừng ở việc lấy thêm được ngữ cảnh. Nhiễu từ đồ thị khiến lợi ích
    đó chưa thành câu trả lời tốt hơn.
  - Global search: sau khi sửa định tuyến (mục 5.5), đưa câu global vào Global làm Answer Relevancy giảm từ 0,460
    xuống 0,319–0,360 và Context Recall giảm từ 0,539 xuống 0,099–0,183. Ở cấu hình này, Global search chưa mang
    lại lợi ích; nút thắt là bước chọn 5 cụm theo cosine.
- **(ii) Độ đo nào trung thực?**
  - "Đúng nguồn" thiên vị phương pháp lấy nhiều ngữ cảnh.
  - "Có bằng chứng" chặt hơn, nhưng gần như không áp dụng được cho câu global.
  - Faithfulness và Answer Relevancy của RAGAS chấm câu từ chối 0 điểm, nên thực chất đang đo tỉ lệ từ chối.
  - Context Precision phụ thuộc định dạng ngữ cảnh, không so được giữa các pipeline khác nhau.
  - Context Recall là độ đo RAGAS ít bị méo nhất trong lần chạy này. Ở g013 (mục 5.5), đây là độ đo duy nhất phát
    hiện một câu trả lời sai nhưng "trung thành" với ngữ cảnh sai.
  - Đối chiếu với chấm tay (mục 5.4): bỏ câu từ chối thì Faithfulness và Answer Relevancy gần như không tương quan
    với điểm người chấm (Spearman 0,13 và 0,09). Context Recall vẫn giữ được 0,43.
  - Đánh giá bằng RAGAS nên kèm chấm tay. Nếu chỉ dùng một độ đo RAGAS thì nên dùng Context Recall, và phải đọc cùng
    tỉ lệ từ chối.
  - Riêng đồ thị tri thức được chấm trực tiếp bằng nhãn chuẩn, không qua LLM (mục 5.6).
    - Đồ thị LLM: F1 thực thể 0,431, F1 quan hệ 0,139.
    - Đồ thị luật: F1 thực thể 0,371, F1 quan hệ 0,025.
- **(iii) Đánh đổi.** GraphRAG tốn thêm ~68 phút và 1.068 lượt gọi LLM để dựng đồ thị, và trả lời chậm hơn Naive ~1,5 s
  mỗi câu (Global ~15 s). Re-ranking không tốn bước dựng, nhưng chậm ~43 s mỗi câu trên CPU.
- **Hạn chế:**
  - Kho tài liệu nhỏ (28 tài liệu).
  - LLM giám khảo là cùng model với LLM trả lời (gpt-4o-mini).
  - GraphRAG nhận nhiều ngữ cảnh hơn.
  - Đồ thị nhiễu: ngày tháng gán nhãn CONCEPT, một số quan hệ ngược chiều, tên loại thực thể lọt vào làm thực thể
    ("METHOD").
  - Phần tài liệu tham khảo của tq01 và tt03 chưa cắt hết, sinh ra các cụm như "Chinese FrameNet", "Tesnière".
  - Chạy một lần, chưa đo độ dao động giữa các lần. Bộ định tuyến đổi kết quả giữa hai lần chạy ở các câu sát ranh
    giới (mục 5.5).
  - Prompt định tuyến mới được chỉnh sau khi xem lỗi trên chính bộ câu hỏi đánh giá.
- **Hướng phát triển:**
  - Global search: map trên toàn bộ cụm ở một cấp (như GraphRAG gốc) thay vì 5 cụm theo cosine; lọc cụm sinh ra từ
    danh mục tài liệu tham khảo.
  - Lọc thực thể chung chung ở bước phân tích câu hỏi.
  - Đặt chunk lên trước đường quan hệ trong ngữ cảnh.
  - Hybrid search (BM25 + vector), đồ thị lớn hơn, fine-tune embedding cho tiếng Việt.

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
- Hướng dẫn chạy lại toàn bộ (README). Kết quả thô: `results/answers.jsonl`, bảng tổng hợp: `results/summary.md`.
- Chạy lại thí nghiệm mục 5.5 (cần prompt định tuyến mới trong `src/pipelines/graph_rag.py`):

  ```bash
  python -m src.cli --results-dir results/global_rerun/auto evaluate --methods graph --ragas --ids g001,g002,g003,g004,g005,g006,g007,g008,g009,g010,g011,g012,g013,s044,s058
  GRAPH_SEARCH_MODE=global python -m src.cli --results-dir results/global_rerun/forced evaluate --methods graph --ragas --ids g001,g002,g003,g004,g005,g006,g007,g008,g009,g010,g011,g012,g013
  ```
- Mục 5.6 (đồ thị luật và chấm đồ thị bằng nhãn người gán):

  ```bash
  python -m src.cli build-graph --extractor rules
  python -m src.cli kg-sample
  python -m src.cli kg-eval
  ```
