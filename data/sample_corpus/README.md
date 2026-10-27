# Kho tài liệu mẫu

7 tài liệu ngắn về xử lý ngôn ngữ tự nhiên tiếng Việt, do nhóm tự biên soạn **chỉ để chạy thử hệ thống**
khi chưa có PDF thật hoặc chưa có API key (`python -m src.cli demo`).

- Không dùng kho này làm dữ liệu thực nghiệm trong báo cáo — kết quả thật phải chạy trên PDF trong `data/pdfs/`.
- Nội dung được viết ngắn gọn, có thể chưa đầy đủ chi tiết so với bài báo gốc.
- Các tài liệu cố ý nhắc lại cùng thực thể (PhoBERT, RoBERTa, XLM-R, VinAI Research, Facebook AI...) để có câu hỏi
  đa bước. Bộ câu hỏi tương ứng: `data/eval/sample_questions.json`.
- Kết quả trích xuất thực thể–quan hệ dựng sẵn cho kho này nằm trong `src/graph/sample.py`, nên dựng được đồ thị
  mẫu mà không cần gọi LLM.
