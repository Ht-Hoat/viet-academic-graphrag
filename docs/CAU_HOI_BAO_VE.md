# Câu hỏi thầy có thể hỏi và ý trả lời

Dùng để tập trước khi báo cáo. Hiểu ý rồi nói bằng lời của mình, đừng học thuộc. Số liệu lấy từ `docs/BAO_CAO.md`.

## Dữ liệu và câu hỏi
**1. Vì sao từ 100 câu lên 130 câu?** Chỉ có 29 câu multi-hop là quá ít để kết luận, mà đây là loại câu GraphRAG được kỳ vọng
mạnh. Thêm 30 câu thì có 59 câu.

**2. Vì sao sửa 23 câu? Có phải sửa để kết quả đẹp hơn không?** Không. Rà với PDF thấy đáp án thiếu, sai nguồn hoặc câu hỏi
chưa rõ. Lý do từng câu ghi ở `data/eval/ra_soat_cau_hoi.csv`. Kết luận trước và sau khi sửa giống nhau.

## Phương pháp
**3. Re-ranking khác tìm kiếm vector ở đâu?** Tìm vector mã hoá câu hỏi và đoạn văn riêng rồi so khoảng cách. Reranker đọc
câu hỏi và đoạn văn cùng lúc nên so được từng chi tiết, nhưng chậm, vì vậy chỉ chấm lại 50 đoạn.

**4. Câu "đa bước" là gì?** Câu phải nối thông tin từ nhiều tài liệu. Ví dụ m043: số ngôn ngữ của mBERT nằm ở bài này, số tham
số nằm ở bài khác.

**5. Lọc từ chung như thế nào? Có dựa vào câu hỏi kiểm tra không?** Bỏ thực thể có ở từ 25% số tài liệu trở lên và thường viết
chữ thường, ví dụ "bài báo", "mô hình". Chỉ tính từ kho tài liệu, không nhìn bộ câu hỏi.

## Kết quả
**6. Vì sao GraphRAG rút gọn chưa hơn Naive?** Đồ thị có nhiễu và top-50 vector đã chứa phần lớn bằng chứng (0,816). Trong số quan hệ do LLM trích xuất, 11% quan hệ khớp đúng tuyệt đối với bộ nhãn (AI gán, nhóm duyệt). Tỉ lệ này không cho biết bao nhiêu quan hệ đúng về nghĩa. So sánh chính không cùng ngân sách ngữ cảnh. Naive RAG 12 đoạn chưa được chấm câu trả lời. Chỉ có thể so sánh khả năng truy hồi bằng chứng.

Trên các câu multi-hop, theo thứ tự Naive RAG, Re-ranking và GraphRAG rút gọn, tỉ lệ đủ mọi nguồn (khớp đến trang khi có nhãn trang) là 0,017 / 0,220 / 0,052, còn tỉ lệ đủ mọi tệp (bỏ qua trang) là 0,390 / 0,492 / 0,500. Trên toàn bộ câu có nguồn chuẩn, hai chỉ số này của GraphRAG dùng 122/125 câu vì thiếu chi tiết nguồn ở m028, g003 và g009. Riêng multi-hop, GraphRAG dùng 58/59 câu, hai phương pháp còn lại dùng đủ 59 câu.

**7. Vậy GraphRAG vô ích?** Không nói vậy được. Kết luận chỉ đúng với 28 tài liệu và cách dựng đồ thị này. Đồ thị vẫn mang về
bằng chứng mới ở 5 câu. Kho lớn hơn có thể cho kết quả khác.

**8. p < 0,001 nghĩa là gì?** Nếu hai hệ thống thật ra ngang nhau thì rất khó gặp chênh lệch lớn cỡ này do may rủi. Còn
p = 0,41 của GraphRAG so với Naive nghĩa là chưa đủ bằng chứng để nói hai bên khác nhau.

**9. Có thể quy chênh lệch điểm cho lọc từ chung không?** Không. GraphRAG rút gọn không dùng một cấu hình prompt định tuyến duy nhất. Kết quả chính dùng lại câu trả lời từ đợt 100 câu cũ, còn các câu mới và biến thể lọc từ chung dùng prompt mới. Chênh lệch giữa hai cấu hình không tách được tác động của bộ lọc. Chênh lệch quan sát là +0,055 (p = 0,088).

## Đánh giá
**10. Kappa 0,355 thấp, điểm có tin được không?** Đồng thuận chỉ ở mức thấp đến trung bình, nhóm ghi rõ trong hạn chế. Nhưng
các chỗ lệch chỉ lệch một mức, và bỏ bất kỳ người chấm nào thì thứ hạng ba hệ thống vẫn giữ nguyên.

**11. Sao chỉ chấm 74 câu?** Chấm hết câu mới và câu đổi đáp án, còn câu cũ lấy mẫu 30 câu rồi nhân trọng số để đại diện cho
cả 130 câu. Một câu (m040) thiếu điểm nên tính trên 73 câu.

**12. Vì sao không dùng RAGAS thay người?** Bỏ câu từ chối ra thì Faithfulness gần như không liên quan tới điểm người chấm
(tương quan 0,07). Nó đo "có bám tài liệu không", không đo "đúng và đủ không".

## Sử dụng AI
**13. Nhóm dùng AI làm gì?** Trả lời đúng như mục 8 của báo cáo: AI viết code thí nghiệm, soạn 30 câu hỏi, rà lượt đầu, gán
nháp nhãn đồ thị, soạn nháp báo cáo. Tác tử AI chấm thử bộ 100 câu cũ để đối chiếu. Bốn thành viên chấm tay theo hình thức chấm mù cho kết quả chính. Chủ dự án xác nhận chấm tay, không dùng AI.

**14. Thầy yêu cầu chạy thử thì làm gì?** `python -m streamlit run app.py`, hoặc tính lại bảng điểm bằng
`python -m src.evaluation.team_grading`. Mỗi bạn nên tự chạy thử ít nhất một lần.
