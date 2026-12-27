# Các dòng nên duyệt trước trong cham_ABC.csv

Agent chấm mù (chỉ đọc cham_ABC.csv, không mở khoá) đánh dấu 40 dòng này là ca khó. Lý do do agent ghi.
Sửa trực tiếp cột `grade` trong `cham_ABC.csv` nếu không đồng ý. Xem thêm các dòng khác nếu có thời gian.

| Câu | Nhãn | Agent chấm | Lý do |
|---|---|---|---|
| s006 | C | đúng | HPSG đúng nhưng thiếu "kết hợp Stanza" |
| s011 | A, B, C | đúng | chỉ nêu F1 84,8 %, thiếu precision/recall |
| s013 | B | một phần | đúng GATE, công cụ chỉ nói chung "bộ tách từ/gán nhãn" |
| s013 | C | một phần | đúng GATE nhưng sai công cụ (VnCoreNLP) |
| s018 | C | một phần | so sánh đúng, thiếu ý chạy nhanh hơn |
| s023 | B, C | một phần | đúng 6 chủ đề, không nêu dữ liệu FAIR |
| s024 | A | một phần | đúng hướng nhưng mức chênh "15,8 %" sai |
| s026 | A | đúng | đủ số, nhưng học phí ghi 83,4 thay vì 83,5 |
| s041 | A, B | một phần | chỉ nói chung seq2seq, gần như lặp lại câu hỏi (có thể là sai) |
| s041 | C | đúng | đúng encoder–decoder attention, thiếu Beam Search |
| s042 | A, B, C | một phần | lấy ROUGE Precision thay vì F-score, thiếu mô tả dữ liệu (xem ghi chú dưới) |
| s045 | C | một phần | chỉ nói "tóm tắt trừu tượng" |
| s048 | C | đúng | nêu 2–2,5 % nhưng gộp hai phương pháp |
| s055 | B | một phần | chỉ nói "bộ dữ liệu tiếng Việt" (có thể là sai) |
| s057 | A | một phần | đúng hai lĩnh vực, số liệu sai |
| m001 | A, C | đúng | đúng hai vai trò, thiếu luận án Hà Mỹ Linh |
| m001 | B | một phần | phản biện đúng nhưng gọi là "tác giả" |
| m002 | C | một phần | đúng luận án, sai vai trò "tác giả" |
| m006 | A | một phần | chỉ đúng tác giả Trần Ngọc Phúc (có thể là sai) |
| m007 | C | sai | chung chung, không nêu nghiên cứu nào |
| m008 | C | một phần | đúng tách câu Baomoi, thêm CNN sai, thiếu PhoBERT |
| m009 | C | đúng | quan hệ PhoBERT–RoBERTa đúng, kết quả chỉ định tính |
| m012 | A, C | sai | nêu tác giả được trích dẫn, không chỉ ra tài liệu |
| m013 | A, B | sai | chỉ nêu "dữ liệu nhận xét" chung chung, sai từ điển cảm xúc |
| m024 | C | một phần | gọi Baomoi là "báo điện tử" (có thể là sai) |
| m028 | A, B | một phần | chỉ nêu tên hai hướng, không gắn nghiên cứu nào |
| g002 | B | một phần | xu hướng chung đúng, chi tiết gán sai |
| g003 | A | một phần | rất mơ hồ, chỉ chạm nhẹ ý tách từ |
| g006 | A | một phần | khoảng 5/8 bài toán nhưng kết luận sai "độ tương đồng" |
| g009 | C | sai | gần như lạc đề, chỉ chạm nhẹ ý hồi chỉ |

**Câu hỏi có vấn đề: s042.** Câu hỏi chỉ hỏi "điểm ROUGE" mà không nói chỉ số nào. Bảng gốc có cả Precision, Recall
và F-score. Đáp án chuẩn lấy F-score (đúng với tài liệu), còn cả 3 câu trả lời lấy hàng Precision. Nhóm chọn một
trong hai cách: giữ `một phần` cho cả 3 dòng, hoặc để trống cả 3 và bỏ câu này khi rà soát câu hỏi.
