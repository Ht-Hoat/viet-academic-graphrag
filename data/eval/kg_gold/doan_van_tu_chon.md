# Đoạn văn chọn để gán nhãn


Mỗi mục `## dNN` là một đoạn. Điền `trang:` rồi dán đoạn văn chép từ thư mục van_ban_sach/ vào giữa hai dòng `---`. Chọn theo quy tắc ở docs/HUONG_DAN_GAN_NHAN.md, mục 1: một đoạn văn trọn vẹn, 600–1.200 ký tự, bắt đầu tìm từ trang ghi ở dòng chú thích của mục. Không sửa dòng `## dNN` và `nguon:`.

## d01
nguon: cx02_cam_xuc_youtube.pdf
trang: 7
<!-- Phân tích cảm xúc phụ đề YouTube tiếng Việt (2024) — bắt đầu tìm từ trang 7 -->
---
Trong nghiên cứu này, chúng tôi sử dụng dữ liệu từ các phụ đề Tiếng Việt trên YouTube. Phụ đề (Subtitles) là văn bản xuất hiện trên màn hình trong quá trình phát video, giúp người xem hiểu được nội dung của video mà không cần phải nghe âm thanh. Các phụ đề thường bao gồm các dòng văn bản chứa lời thoại, thông tin cần thiết hoặc mô tả về âm thanh và hành động trong video. Điều này giúp người xem có thể theo dõi và hiểu rõ hơn về nội dung của video một cách thuận tiện.
Bộ dữ liệu bao gồm tổng cộng 7.180 phụ đề Tiếng Việt sau quá trình lọc bỏ những video không có phụ đề. Sau đó dữ liệu được nhóm lại và chia thành ba lớp: 3048 phụ đề được đánh nhãn tích cực, 2952 phụ đề được đánh nhãn tiêu cực và 1180 phụ đề được đánh nhãn trung tính.
---

## d02
nguon: cx06_tomtat_la_xuan_huong.pdf
trang: 16
<!-- Tóm tắt luận án: học máy thống kê cho phân tích quan điểm (Nguyễn Thị Xuân Hương) — bắt đầu tìm từ trang 16 -->
---
Chúng tôi đã giới thiệu hai phương pháp cho phân tích chủ quan, trong đó phương pháp trích đặc trưng ngôn ngữ dựa vào các mẫu cú pháp và sử dụng bộ phân loại MEM cho độ chính xác cao (92.1%) cho dữ liệu đánh giá phim ảnh tiếng Anh. Phương pháp thống kê mới thứ 2 được chúng tôi giới thiệu để làm giàu các đặc trưng dựa trên các mẫu từ loại cho phân lớp khách quan tiếng Việt được phát triển dựa trên ý tưởng của phương pháp thứ nhất. Sử dụng SVM và NB để phân loại chủ quan, bằng cách kết hợp unigram, Bigram và từ trích xuất từ mẫu từ loại, hệ thống đạt được độ chính xác là 84,04 % với trường hợp tốt nhất trên phân loại SVM. Trong tương lai, chúng tôi sẽ mở rộng các đặc trưng bằng cách sử dụng các nhãn từ loại khác và khai thác thêm các khuôn mẫu mới.
---

## d03
nguon: cx08_hcmue_phobert.pdf
trang: 7
<!-- Bài dùng PhoBERT (Tạp chí Khoa học ĐHSP TP.HCM, mã 3620) — bắt đầu tìm từ trang 5 -->
---
Bài báo này đã đóng góp bộ dữ liệu dành cho bài toán phân tích thái độ người dùng.
Đặc biệt ở việc thu thập dữ liệu một cách tự động bằng Selenium. Từ việc thu thập dữ liệu, phân tích dữ liệu, nhìn thấy được các phản hồi mang tính góp ý, mặt chưa tốt được gán nhãn tiêu cực cao hơn các hai nhãn còn lại. Điều này giúp cho doanh nghiệp xem xét cải thiện và phát triển tốt hơn.
Bài báo đề xuất mô hình BERT giải quyết tốt bài toán trên bộ dữ liệu tiếng Việt cho các kết quả cao hơn hẳn so với những mô hình trước khi BERT ra đời như KNN, LSTM.
Bài báo cũng tích hợp xây dựng website trải nghiệm mô hình BERT sử dụng các công nghệ tiên tiến hiện nay như FastAPI, ReactJS cũng như ứng dụng các API được các doanh nghiệp, tổ chức công bố ra bên ngoài phục vụ cho việc làm dữ liệu.
---

## d04
nguon: cx09_tnu_5101.pdf
trang: 6
<!-- Phân tích ý kiến theo khía cạnh trên bình luận phản hồi của sinh viên cho tiếng Việt (Tôn Nữ Thị Sáu, Đỗ Phước Sang, Phạm Thị Thu Trang, 2021) — bắt đầu tìm từ trang 5 -->
---
Đối với mô hình kết hợp BiLSTM-CNN, chúng tôi sử dụng mô hình mạng hồi quy 2 chiều LSTM với giá trị mỗi số chiều của chiều ẩn là 128 chiều. Số lượng bộ lọc trong mỗi lớp tích chập của chúng tôi có 128 bộ lọc với kích thước kernel tương ứng 2,3,4 từ vựng với hàm kích hoạt ReLU. Giá trị tốc độ học của hàm tối ưu Adam được chọn với giá trị 0,001. Giá trị batch size để huấn luyện mô hình được gán là 32. Đối với mô hình học sâu CNN thì chúng tôi sử dụng 3 bộ lọc tích chập khác nhau với kích thước tương tự như mô hình kết hợp là 3 lớp tích chập với kernel là 2,3,4. Còn đối mô hình LSTM thì số mỗi số chiều của chiều ẩn có giá trị là 128. Cả hai mô hình CNN và LSTM đều sử dụng một bộ nhúng từ word2vec3 đã huấn luyện trên tập dữ liệu các bài báo tin tức với số chiều của mỗi véc-tơ là 300 chiều. Các mô hình máy học truyền thống như Naïve Bayers, SVM, Neural Network thì chúng tôi áp dụng kỹ thuật Grid Search để lựa chọn ra các tham số mô hình trên tập phát triển của bộ dữ liệu.
---

## d05
nguon: cx12_khai_niem_phan_tich_cam_xuc.pdf
trang: 
<!-- Một số khái niệm và hướng tiếp cận phân tích cảm xúc - áp dụng cho tiếng Việt (Trần Khải Thiện, Phùng Mai Sương Tiếu, 2022) — bắt đầu tìm từ trang 4 -->
<!-- KHÔNG CHỌN: tài liệu bị hỏng font ở mọi trang ("đ ợc", "khía cạ h", "ph ơ pháp"), không có đoạn nào đạt yêu cầu. -->
---

---

## d06
nguon: hd01_quy_dinh_hoc_tap_bert.pdf
trang: 6
<!-- Hệ thống tự động giải đáp quy định học tập (BM25 + BERT) (2023) — bắt đầu tìm từ trang 6 -->
---
Đoạn văn bản có độ liên quan cao nhất ở bước truy xuất sẽ làm đầu vào cho việc trích xuất nội dung tương ứng cho đầu ra. Câu trả lời trích xuất được trích xuất từ đoạn văn bản ứng với câu hỏi đó. Ở đây, câu hỏi và đoạn văn bản được đưa vào mô hình học sâu trích xuất câu trả lời và mô hình sẽ đưa ra kết quả với độ chính xác ứng với mỗi câu trả lời. Chúng tôi sử dụng mô hình BERT để trích xuất câu trả lời.
Đầu vào của mô hình BERT bao gồm 1 câu hỏi và đoạn văn bản tương ứng. Các từ trích xuất đặc trưng bằng Token Embedding, đồng thời nhúng thêm segment embeddings để phân biệt câu hỏi với đoạn văn bản và Position Embedding để chỉ định vị trí của các từ trong chuỗi như hình 5.
---

## d07
nguon: hd02_phobert_chatbot_khach_san.pdf
trang: 9
<!-- Cải tiến PhoBERT tăng khả năng hiểu tiếng Việt của chatbot khách sạn — bắt đầu tìm từ trang 8 -->
---
Trong bước cấu hình hoạt động ML-Chatbot, chúng tôi sử dụng thêm hai mô hình tiền huấn luyện sau đây nhằm đánh giá và so sánh với mô hình tinh chỉnh PhoBERT:
(1) Với mô hình BERT, chúng tôi chọn bert-base-multilingual-cased14 được lưu trữ trên thư viện tiền huấn luyện Huggingface có thể sử dụng với 12 lớp ẩn được luấn luyện trên 104 ngôn ngữ (bao gồm tiếng Việt) và phân biệt chữ hoa và chữ thường.
(2) Mô hình FastText do Facebook phát triển theo phương pháp n-gram (tần suất xuất hiện của n kí tự liên tiếp xuất hiện trong dữ liệu), huấn luyện trên 157 ngôn ngữ. Chúng tôi tải thư viện cc.vi.300.bin15 (hơn 7 GB) tiền huấn luyện mô hình FastText dành cho ngôn ngữ tiếng Việt để sử dụng trong cấu hình hoạt động của ML-Chatbot.
---

## d08
nguon: hd08_tuong_dong_cau_hoi.pdf
trang: 7
<!-- So sánh độ tương đồng câu hỏi trong diễn đàn (2025) — bắt đầu tìm từ trang 5 -->
---
Để đảm bảo hệ thống có thể nhận diện chính xác các cặp câu hỏi trùng lặp, việc xây dựng một tập dữ liệu huấn luyện chất lượng là vô cùng quan trọng. Tập dữ liệu kiểm tra được lựa chọn từ bộ dữ liệu đã xây dựng trước đó, bao gồm các cặp câu hỏi đã được gán nhãn rõ ràng theo hai nhóm là tương đồng và không tương đồng về mặt ý nghĩa. Dữ liệu kiểm tra được chọn lọc nhằm đảm bảo tính đa dạng về chủ đề, cách diễn đạt và độ phức tạp, giúp đánh giá chính xác năng lực phân biệt của hệ thống trong các tình huống thực tế. Việc chuẩn bị kỹ lưỡng này giúp đảm bảo đầu vào phù hợp và kết quả đánh giá phản ánh đúng hiệu quả của mô hình.
---

## d09
nguon: ne01_ner_crf.pdf
trang: 3
<!-- Nhận dạng thực thể định danh tiếng Việt dựa trên CRF++ — bắt đầu tìm từ trang 3 -->
---
Hiện nay, đã có một số hệ thống nhận dạng thực thể định danh trong văn bản tiếng Việt được xây dựng như “Hệ thống nhận dạng thực thể trong văn bản tiếng Việt sử dụng mô hình CRF” của tác giả Nguyễn Cẩm Tú [4], “Hệ thống nhận dạng thực thể trong văn bản tiếng Việt phát triển trên mã nguồn mở Gate” của tác giả Nguyễn Bá Đạt [11],… Tuy nhiên, các hệ thống này chỉ công bố các mô hình sử dụng và kết quả thu được của hệ thống, không thể hiện rõ các công cụ cũng như các bước cụ thể để xây dựng một hệ thống.
Trong bài báo này, hệ thống nhận dạng tên riêng trong các văn bản tiếng Việt được xây dựng, bao gồm 2 thành phần: hệ thống huấn luyện và ứng dụng nhận dạng thực thể.
---

## d10
nguon: ne02_ner_hue.pdf
trang: 4
<!-- Nhận dạng thực thể định danh (Nguyễn Lê Trung Thành) — bắt đầu tìm từ trang 4 -->
---
Dữ liệu được thu thập từ 200 bài báo của các trang báo điện tử thanhnien.vn, tuoitre.vn và vnexpress.net. Các tài liệu được chuẩn hóa để có cùng một loại mã (encoding) là UTF-8. Các ký hiệu không cần thiết phát sinh từ quá trình sao chép nội dung trang web như *,^ và các chú thích ảnh viết bằng tiếng Việt không dấu như “tong-thong-Barack-Obama-doc-dien-van” sẽ được loại bỏ trước khi văn bản được đưa vào tập dữ liệu chính thức.
Sau đó, dữ liệu được trộn lẫn và chia làm 2 phần một cách ngẫu nhiên: phần 1 (ký hiệu D1) gồm 150 bài báo, phần 2 (ký hiệu D2) gồm 50 bài báo. Tập dữ liệu D1 được sử dụng để tạo các từ điển và tập luật. Tập dữ liệu D2 được dùng để kiểm tra. Các thực thể định danh trong tập dữ liệu D2 được gán nhãn bằng phương pháp thủ công.
---

## d11
nguon: ne03_rut_trich_van_ban_khoa_hoc.pdf
trang: 8
<!-- Rút trích nội dung chính của văn bản khoa học tiếng Việt dựa trên cấu trúc — bắt đầu tìm từ trang 6 -->
---
Trong đề tài cũng như trong chương trình đã sử dụng cả hai công thức, là công thức TF.IDF và công thức Information Significant Score [5] để đánh giá độ quan trọng cho từng câu.
Đây là hai công thức đã có từ trước, việc quyết định công thức nào phù hợp với bài toán rút trích này hoặc công thức nào cho độ chính xác cao hơn sẽ được thực nghiệm qua chương trình. Bên cạnh đó với công thức tính độ đo cục bộ và toàn cục đề tài cũng xét kết quả đánh giá câu theo hai quan niệm như đã đề cập ở phần trước là quan niệm thông thường và quan niệm của Makoto
[6].
Qua kết quả thực nghiệm đề tài đã nhận thấy để đạt được kết quả tốt hơn thì nên chọn lựa sử dụng phương pháp kết hợp độ đo cục bộ và toàn cục (TF.IDF) với cách đánh giá câu theo quan niệm câu càng chứa nhiều từ có độ quan trọng cao thì câu đó càng có độ quan trọng cao.
---

## d12
nguon: ne06_trich_rut_quan_he_lan_truyen_nhan.pdf
trang: 7
<!-- Relation extraction in Vietnamese text using label propagation (2014) — bắt đầu tìm từ trang 7 -->
---
Để tính độ tương tự ngữ nghĩa giữa hai từ nào đó, trước tiên ta sẽ tìm hai từ đó trong từ điển từ để tìm lớp khái niệm mà hai từ đó thuộc. Sau đó dựa trên cây phân cấp ngữ nghĩa sẽ tính khoảng cách giữa lớp khái niệm mà hai từ thuộc. Ví dụ:
Đối với hai từ “con trai” và “con mèo” tìm trong từ điển Vietlex thì từ “con trai” thuộc lớp Person và từ “con mèo” thuộc lớp Animal. Lớp Person và lớp Animal có khoảng cách là 2 trên cây phân cấp ngữ nghĩa.
Một ví dụ khác:
Khi tìm trong từ điển Vietlex, từ “nông dân” thuộc lớp Person và từ “công dân” cũng thuộc lớp Person. Vậy hai từ này có khoảng cách là 1 trên cây phâp cấp ngữ nghĩa.
---

## d13
nguon: nl01_thuc_the_danh_tu_rieng.pdf
trang: 3
<!-- Trích rút và phân loại thực thể danh từ riêng cho kho ngữ liệu — bắt đầu tìm từ trang 3 -->
---
Việc sử dụng thuật toán Maximum Matching cần chuẩn bị một bộ từ điển tiếng Việt. Dựa vào thuật toán này, chương trình so khớp thực thể cần kiểm tra với tập hợp từ vựng có trong từ điển nhằm loại bỏ những từ không phải danh từ riêng. Mục đích của bước này là loại bỏ tất cả các từ trong văn bản trùng khớp với các từ có trong từ điển bằng cách áp dụng hướng đi của một trong những phương pháp phân đoạn từ là Maximum Matching [2], [8], [9]. Các từ còn lại sẽ là danh từ riêng.
Ngoài ra, danh từ riêng hầu hết bắt đầu bằng chữ hoa, đây là một dấu hiệu dễ nhận dạng nhất.
Sau khi có danh sách các danh từ riêng, chúng ta tiến hành nhận biết các danh từ riêng đó thuộc lớp danh từ riêng nào. Chẳng hạn, Trần Hưng Đạo, Võ Nguyên Giáp, Nguyễn Hoàng thuộc lớp Tên người; Hà Nội, Huế, Đà Nẵng thuộc lớp Địa danh. Việc nhận biết, phân loại danh từ riêng này dựa vào quan hệ giữa các thực thể trong văn bản và so khớp các thực thể tiền tố và hậu tố với tập hợp các từ ngữ cảnh nhằm chỉ địa danh hoặc con.
---

## d14
nguon: pl01_khao_sat_phan_loai.pdf
trang: 5
<!-- Khảo sát các mô hình phân loại văn bản tiếng Việt (Nguyễn Chí Hiếu, 2022) — bắt đầu tìm từ trang 5 -->
---
Bề mặt quyết định chỉ được xác định bởi các điểm dữ liệu có khoảng cách chính xác 1/|| w⃗⃗⃗ || từ mặt phẳng quyết định. Những điểm đó được gọi là vectơ hỗ trợ và là những phần tử hiệu quả duy nhất trong tập huấn luyện. Tuy nhiên, SVM không thích hợp để phân loại các tập dữ liệu lớn hoặc kho ngữ liệu văn bản vì độ phức tạp huấn luyện của SVM phụ thuộc nhiều vào kích thước đầu vào. Một SVM đa nhân mới được phát triển trong [35] để xử lý dữ liệu nhiều chiều. Kết quả kiểm tra của họ đã chứng minh rằng mô hình phân loại SVM đa nhân mới có độ chính xác tốt hơn so với SVM cổ điển, trong khi việc huấn luyện nhanh hơn đáng kể so với một số mô hình phân loại SVM khác.
---

## d15
nguon: pl02_phan_loai_web.pdf
trang: 10
<!-- Phân loại nội dung tài liệu web tiếng Việt — bắt đầu tìm từ trang 7 -->
---
Như vậy, khi sử dụng hệ số Cosine để tính độ tương đồng trong phân loại văn bản sẽ cho kết quả tốt hơn sử dụng tần suất chủ đề trên toàn bộ dữ liệu. Kết quả phân loại đạt độ chính xác so với dữ liệu mẫu là 77,1 %, trong số 22,9 % còn lại thì dữ liệu mẫu đưa sai là 12,9 % và hệ thống phân loại sai là 10 %. Suy ra, tỉ lệ trung bình độ chính xác của hệ thống đạt 90 %.
Kết quả 90 % là khả quan, trong khi các tập đặc trưng là các dữ liệu có dạng liên kết với nhau, vì thế có nhiều khả năng một tài liệu văn bản có thể thuộc 1 thể loại, 2 thể loại hoặc nhiều thể loại hệ thống sẽ gán tài liệu vào thể loại có hệ số cao nhất. Biểu diễn các tập đặc trưng như hình 7.
---

## d16
nguon: pl04_gom_cum_phobert.pdf
trang: 6
<!-- Gom cụm bài báo theo chủ đề với PhoBERT — bắt đầu tìm từ trang 6 -->
---
Hình 5 mô phỏng quá trình thực hiện việc phân loại một câu vào chủ đề AI được mô tả chi tiết như sau:
Bước 1: Đầu vào là câu “IoT được ứng dụng rộng rãi trong đời sống xã hội”, sử dụng RDRSegmenter của VnCoreNLP để tách từ trong câu.
Bước 2: Thêm token [CLS] để bắt đầu câu đầu tiên và kết thúc mỗi câu là token [SEP] để nhận biết từng câu trong đoạn văn. Sử dụng BPE để mã hóa câu dưới dạng từ phụ (subword) thành các chỉ mục (index) dạng số dùng cho mô hình huấn luyện.
Bước 3: Đưa tokenizer vào mô hình huấn luyện trước của PhoBERT, dùng hàm Softmax để tính xác suất cho từng chủ đề.
Bước 4: Lấy giá trị lớn nhất trong vectơ ở bước 3 và trả kết quả như hình 5.
---

## d17
nguon: pl07_phobert_naive_bayes.pdf
trang: 6
<!-- So sánh PhoBERT và Naive Bayes trên bình luận của sinh viên (2026) — bắt đầu tìm từ trang 6 -->
---
Trong nghiên cứu này, PhoBERT được sử dụng để xây dựng biểu diễn ngữ nghĩa của văn bản, làm đầu vào cho mô hình phân loại. Các phản hồi văn bản sau khi tiền xử lý được chuyển đổi thành chuỗi token thông qua bộ tokenizer tương ứng. Bộ tokenizer này thực hiện việc ánh xạ văn bản đầu vào sang dạng chuỗi token phù hợp với kiến trúc của PhoBERT, đồng thời tự động chèn các token đặc biệt theo quy định của mô hình.
Trong kiến trúc của PhoBERT, một token đặc biệt gọi là classification token (CLS) [11] được đặt ở đầu mỗi chuỗi đầu vào và được sử dụng để biểu diễn ngữ nghĩa tổng thể của toàn bộ phản hồi. Trong quá trình fine-tuning, PhoBERT đóng vai trò là bộ mã hóa ngữ cảnh, học biểu diễn ngữ nghĩa hai chiều của văn bản dựa trên cơ chế self-attention.
---

## d18
nguon: pl09_phan_loai_cau_haui.pdf
trang: 47
<!-- Đề án thạc sĩ: Nghiên cứu kỹ thuật phân loại câu trong xử lý ngôn ngữ tự nhiên bằng mô hình học sâu (Nguyễn Tuấn Dũng, 2025) — bắt đầu tìm từ trang 47 -->
---
N-grams là một kỹ thuật phổ biến trong xử lý ngôn ngữ tự nhiên, được sử dụng để trích xuất và biểu diễn các mẫu ngôn ngữ trong văn bản. Trong N-grams,
"N" biểu thị số lượng từ liên tiếp được nhóm lại với nhau để tạo thành một chuỗi.
Ví dụ, với N=1, chúng ta có "unigram", với N=2, chúng ta có "bigram", và với N=3, chúng ta có "trigram". N-grams được sử dụng rộng rãi trong phân loại câu vì chúng cho phép nắm bắt được ngữ cảnh cục bộ và mối quan hệ giữa các từ liên tiếp trong văn bản.
N-grams được sử dụng trong phân loại câu để tạo ra các đặc trưng ngữ nghĩa từ văn bản. Khi sử dụng N-grams, các câu được chuyển đổi thành các vector đặc trưng, trong đó mỗi phần tử đại diện cho tần suất xuất hiện của một N-gram cụ thể. Các thuật toán học máy sau đó có thể sử dụng các vector này để phân loại câu.
---

## d19
nguon: tg01_tin_gia_hcmue.pdf
trang: 7
<!-- Một số phương pháp phát hiện tin tức giả mạo trong tiếng Việt (2023) — bắt đầu tìm từ trang 7 -->
---
Phương pháp SVM yêu cầu dữ liệu được diễn tả như các vector của các số thực. Như vậy nếu đầu vào chưa phải là số thì ta cần phải tìm cách chuyển chúng về dạng số của SVM Tiền xử lí dữ liệu: Thực hiện biến đổi dữ liệu phù hợp cho quá trình tính toán, tránh các số quá lớn mô tả các thuộc tính. Thường nên co giãn (scaling) dữ liệu để chuyển về đoạn
[-1, 1] hoặc [0, 1].
Chọn hàm hạt nhân: Lựa chọn hàm hạt nhân phù hợp tương ứng cho từng bài toán cụ thể để đạt được độ chính xác cao trong quá trình phân lớp. Thực hiện việc kiểm tra chéo để xác định các tham số cho ứng dụng.
Điều này cũng quyết định đến tính chính xác của quá trình phân lớp. Sử dụng các tham số cho việc huấn luyện với tập mẫu.
---

## d20
nguon: tg03_tong_quan_tin_gia.pdf
trang: 6
<!-- Tổng quan phát hiện tin giả tiếng Việt (2022) — bắt đầu tìm từ trang 5 -->
---
Trong mô hình mạng nơ-ron thông thường, chúng ta coi input là các dữ liệu độc lập, không có mối liên hệ với nhau.
Tuy nhiên, trong ngôn ngữ tự nhiên thì mối liên hệ giữa các từ và ngữ cảnh đóng một vai trò quan trọng, quyết định ý nghĩa của câu văn. Do đó việc áp dụng mô hình mạng nơ-ron thông thường vào các bài toán xử lý ngôn ngữ tự nhiên thường không đạt kết quả mong muốn.
Để khắc phục nhược điểm này, chúng ta sử dụng mô hình mạng nơ-ron hồi quy (Recurrent Neural Network -RNN). RNN coi dữ liệu đầu vào là một chuỗi liên tục và có thứ tự (Sequence), nối tiếp nhau theo thứ tự thời gian.
Ví dụ như một đoạn văn bản có thể được coi là một chuỗi các từ (words) hoặc là một chuỗi các ký tự (character). Tại thời điểm t, với dữ liệu đầu vào xt ta có kết quả output là yt. Tuy nhiên, khác với mạng nơ-ron thường, yt lại được sử dụng là input để tính kết quả output cho thời điểm (t+1).
---

## d21
nguon: tg04_tuong_dong_cosine.pdf
trang: 4
<!-- So sánh độ tương đồng văn bản bằng độ đo cosine — bắt đầu tìm từ trang 4 -->
---
Để phát hiện một tài liệu có phải là tài liệu đi sao chép hay không, đơn giản nhất là so sánh tài liệu cần kiểm tra đó với các tài liệu khác trong cơ sở dữ liệu. Ý tưởng là coi tài liệu kiểm tra như một véc-tơ và xếp hạng các tài liệu dựa vào sự tương đồng với tài liệu cần kiểm tra. Để so sánh 2 véc-tơ có thể tính khoảng cách giữa 2 véc-tơ hoặc tính góc tạo ra bởi 2 véc-tơ. Tuy nhiên, cách tính khoảng cách có nhược điểm là không chính xác, bởi khoảng cách lớn với các véc-tơ có chiều dài khác nhau. Do vậy, thường dựa vào góc trong không gian véc-tơ hơn là so sánh về khoảng cách.
Từ những phân tích trên, chương trình áp dụng độ đo cosine làm độ đo sự tương đồng giữa các văn bản.
---

## d22
nguon: tm01_trich_rut_hoc_tang_cuong.pdf
trang: 5
<!-- Kết hợp học sâu và học tăng cường cho tóm tắt văn bản hướng trích rút (2021) — bắt đầu tìm từ trang 5 -->
---
Phương pháp đề xuất được thử nghiệm trên hai bộ dữ liệu: CNN của bộ dữ liệu CNN/Daily Mail [25] cho tiếng Anh và Baomoi cho tiếng Việt. Bộ dữ liệu CNN/Daily Mail gồm 312.085 bài báo tin tức (bộ dữ liệu CNN có 92.579 bài báo) và các câu nổi bật đi kèm trong mỗi bài báo được sử dụng để đánh giá độ chính xác của bản tóm tắt đầu ra. Số câu nổi bật trung bình xấp xỉ 3 nên bản tóm tắt cũng chọn 3 câu cho tương ứng. Bộ dữ liệu Baomoi được thu thập từ các bài báo tin tức của trang báo điện tử Việt Nam (http://baomoi.com) gồm 1.000.847 bài báo tin tức. Mỗi bài báo gồm 3 phần: tiêu đề, tóm tắt và nội dung. Phần tóm tắt có trung bình xấp xỉ 2 câu, được sử dụng làm cơ sở để sinh bản tóm tắt gồm 2 câu và đánh giá độ chính xác của bản tóm tắt đầu ra.
---

## d23
nguon: tm02_seq2seq.pdf
trang: 5
<!-- Tóm tắt văn bản tiếng Việt tự động với mô hình Sequence-to-Sequence (Lâm Quang Tường, Phạm Thế Phi, Đỗ Đức Hào, 2017) — bắt đầu tìm từ trang 5 -->
---
Trong mô hình Sequence-to-Sequence, bộ giải mã được điều khiển bởi một câu đã được mã hoá để tạo ra một câu mới. Tại mỗi bước lặp t, bộ giải mã cần đưa ra quyết định từ nào để sinh ra như từ thứ t trong câu. Vấn đề là chúng ta không biết chính xác chuỗi từ cần phải sinh ra để cực đại hoá xác suất có điều kiện tổng thể. Để giải quyết vấn đề này, thuật toán Beam Search Optimization đã được Sam Wiseman và Alexander M. Rush đề xuất (2016).
Beam Search với độ rộng K sao cho tại mỗi bước đưa ra K đề xuất và tiếp tục giải mã với một trong số chúng.
Thay vì tính xác suất của từ kế tiếp, chúng ta sử dụng cách tạo ra điểm số (không phải xác suất) cho các chuỗi câu.
---

## d24
nguon: tm05_tomtat_la_tran_trung.pdf
trang: 18
<!-- Tóm tắt luận án: tóm tắt đoạn văn bản tiếng Việt theo hướng tạo sinh (Trần Trung, 2019) — bắt đầu tìm từ trang 17 -->
---
Luận án phân tách rõ ràng thành từng câu và đánh chỉ số vị trí để phân biệt thứ tự các câu trong đoạn văn bản. Sau khi phân tích cấu trúc ngữ đoạn từng câu xuống đến mức từ vựng, sẽ mô tả đặc điểm cú pháp và ngữ nghĩa của từng từ vựng tùy thuộc vào từ loại:
đối tượng, hành động, trạng thái, quá trình. Những đặc điểm này được lần lượt thêm vào danh sách U và Con của CT-BD-DN.
Thành phần tìm kiếm yếu tố tiền ngữ tương ứng của từng đại từ hồi chỉ dựa trên những chỉ số riêng biệt và điều kiện đặc điểm của các đối tượng đã có trong danh sách U và danh sách Con của CT-BD-DN. Luận án đề xuất những chiến lược tìm kiếm dựa trên: (a) những ràng buộc là những điều kiện trong đó những ứng viên yếu tố tiền ngữ hay đại từ hồi chỉ phải thỏa mãn; (b) những heuristic với độ ưu tiên cho phép tách biệt những ứng viên yếu tố tiền ngữ và những đại từ hồi chỉ cùng thỏa những ràng buộc.
---

## d25
nguon: tm06_tomtat_la_le_ngoc_thang.pdf
trang: 15
<!-- Tóm tắt luận án: tóm tắt văn bản báo mạng tiếng Việt theo hướng trích rút (Lê Ngọc Thắng, 2025) — bắt đầu tìm từ trang 14 -->
---
Hình 3.6. thể hiện sự so sánh tuyệt đối số câu trích đúng trong tập S30 đối với từng phương pháp. Trong tập S30 các chuyên gia lựa chọn tổng số 624 câu của 100 văn bản. Kết quả số câu trích đúng với mỗi phương pháp như sau: Thuật toán TextRank cơ sở là 375 câu. Thuật toán TextRank sử phương pháp tính độ tương đồng theo đề xuất của luận án là 388 câu. Thuật toán LexRank cơ sở là 380 câu. Thuật toán LexRank sử phương pháp tính độ tương đồng theo đề xuất của luận án là 390 câu.
Kết quả cho thấy không có nhiều sự chênh lệnh giữa kết quả tốt nhất (390 câu) và kết quả hạn chế nhất (375 câu) là 2% tổng số câu của tập S03 cho thấy sự ổn định của phương pháp đồ thị trong tóm tắt văn bản.
---

## d26
nguon: tq01_xu_ly_tieng_viet_cntt.pdf
trang: 8
<!-- Về xử lý tiếng Việt trong công nghệ thông tin (Hồ Tú Bảo, Lương Chi Mai) — bắt đầu tìm từ trang 8 -->
---
Lĩnh vực nghiên cứu của nhận dạng tiếng nói là khá rộng liên quan đến nhiều ngành khác nhau, như xử lý tín hiệu số (digital signal proccessing), vật lý hay âm học (acoustic), nhận dạng mẫu, lý thuyết thông tin và khoa học máy tính (information and computer science theory), ngôn ngữ học (linguistics), sinh lý học (physiology), tâm lý học ứng dụng (applied psychology). Các hệ thống nhận dạng tiếng nói có thể được phân chia thành hai loại khác nhau: hệ thống nhận dạng từ rời rạc và hệ thống nhận dạng từ liên tục. Trong hệ thống nhận dạng tiếng nói liên tục, người ta lại phân biệt hệ thống nhận dạng có kích thước từ điển nhỏ và hệ thống nhận dạng với kích thước từ điển trung bình hoặc lớn.
---

## d27
nguon: tt02_phan_tich_cu_phap_xac_suat.pdf
trang: 6
<!-- Phân tích cú pháp xác suất tiếng Việt (Nguyễn Quốc Thể, Lê Thanh Hương) — bắt đầu tìm từ trang 6 -->
---
Phương pháp này kế thừa được những kết quả trong cách biểu diễn PCFG, đưa thêm thành phần từ vào luật và coi xác suất mỗi thành phần con là độc lập với nhau. Phương pháp này có tính đến mức độ kết hợp giữa hai phía trong vế phải của luật. Một nhược điểm của mô hình Charniak [1] là đối với những luật không có trong tập mẫu thì P(Ln…L1 H R1…Rm| P,h)
= 0. Nói cách khác, mô hình này không cho phép sinh ra các luật cú pháp hay cách kết hợp các thành phần ngữ pháp mới không cho sẵn trong tập mẫu.
Mô hình của Collins [5] giải quyết được vấn đề này. Collins lấy xác suất của thành phần trung tâm làm trọng tâm để phân tích các thành phần sau.
---

## d28
nguon: tt03_tomtat_la_ha_my_linh.pdf
trang: 23
<!-- Tóm tắt luận án: kho ngữ liệu cú pháp-ngữ nghĩa tiếng Việt (Hà Mỹ Linh, 2025) — bắt đầu tìm từ trang 22 -->
---
Chương này đã trình bày chi tiết về quá trình xây dựng mạng động từ viVerb-Net cho tiếng Việt, một hệ thống nhằm phân loại và nhóm các động từ theo ngữ nghĩa và cú pháp một cách có hệ thống. Trước tiên, việc khảo sát kho từ vựng VCL và VerbNet đã được thực hiện, tiếp theo là quá trình phân cụm các động từ trong VCL và xây dựng được 100 cụm động từ cơ bản cho tiếng Việt. Mỗi cụm động từ đều được phát triển đầy đủ với các thành phần quan trọng như vai nghĩa, khung cú pháp với các ràng buộc cú pháp và ngữ nghĩa, thông tin về vị từ ngữ nghĩa. Mặc dù kết quả này vẫn chưa bao quát hết toàn bộ các động từ tiếng Việt, nhưng đã đặt nền móng quan trọng cho việc xây dựng hệ thống mạng động từ trong tương lai, hỗ trợ cho việc phát triển các mô hình biểu diễn và phân tích ngữ nghĩa sâu hơn trong ngữ cảnh tiếng Việt.
---

## d29
nguon: pl09_phan_loai_cau_haui.pdf
trang: 48
<!-- Đề án thạc sĩ: Nghiên cứu kỹ thuật phân loại câu trong xử lý ngôn ngữ tự nhiên bằng mô hình học sâu (Nguyễn Tuấn Dũng, 2025) — bắt đầu tìm từ trang 47 -->
---
Mạng nơ-ron tích chập (Convolutional neural networks - CNN) là một mô hình học sâu mạnh mẽ, ban đầu CNN chủ yếu được sử dụng trong thị giác máy tính. CNN đã tạo nên những đột phá lớn trong phân loại hình ảnh và là cốt lõi của hầu hết các hệ thống thị giác máy tính ngày nay, từ việc gắn thẻ ảnh tự động của Facebook đến xe tự lái. Tuy nhiên trong những năm gần đây, CNN đã được điều chỉnh thành công để áp dụng trong nhiều tác vụ xử lý ngôn ngữ tự nhiên, bao gồm phân loại câu [12]. CNN trong phân loại câu có khả năng tự động trích xuất các
đặc trưng từ câu, giúp hệ thống đạt được hiệu suất cao trong việc phân loại các loại câu khác nhau.
---

## d30
nguon: tt03_tomtat_la_ha_my_linh.pdf
trang: 24
<!-- Tóm tắt luận án: kho ngữ liệu cú pháp-ngữ nghĩa tiếng Việt (Hà Mỹ Linh, 2025) — bắt đầu tìm từ trang 22 -->
---
Sau đó, luận án tiến hành thu thập và xây dựng kho ngữ liệu từ nhiều nguồn khác nhau như kho ngữ liệu VietTreebank, tiểu thuyết Hoàng tử bé, các đánh giá dịch vụ (nhà hàng, khách sạn), và các bài báo điện tử. Kho ngữ liệu phụ thuộc – với hơn 9,000 câu (trong đó 3,000 câu đã được tích hợp vào kho UD hồi tháng 11 năm 2022) đã được chú giải theo quy trình chuẩn hóa, đảm bảo chất lượng và tính nhất quán. Độ đồng thuận giữa các chuyên gia gán nhãn đạt 91% cho thấy độ chính xác và tin cậy cao của ngữ liệu được xây dựng.
Kho ngữ liệu này cùng với tài liệu hướng dẫn chi tiết đã được công khai trên GitHub2 và sử dụng trong cuộc thi về phân tích cú pháp phụ thuộc tiếng Việt tại hội thảo về Xử lí ngôn ngữ tự nhiên và tiếng nói tiếng Việt (VLSP 2020).
---
