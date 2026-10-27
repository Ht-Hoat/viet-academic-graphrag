# Khung báo cáo

> Chỗ `[...]` là số liệu cần điền sau khi chạy trên dữ liệu thật; ghi kèm lệnh / file lấy ra số liệu đó.

## 1. Mở đầu
- Lý do chọn đề tài: LLM bịa thông tin, tri thức đóng băng; RAG khắc phục; Naive RAG yếu với câu đa bước.
- Ba câu hỏi nghiên cứu: (i) GraphRAG cải thiện bao nhiêu, nhất là câu đa bước; (ii) độ đo nào phản ánh trung thực
  chất lượng; (iii) đánh đổi chất lượng – độ phức tạp – thời gian.
- Phạm vi: tài liệu học thuật tiếng Việt lĩnh vực xử lý ngôn ngữ tự nhiên; dùng model có sẵn, không fine-tune.

## 2. Tổng quan
- RAG (Lewis và cộng sự, 2020); re-ranking bằng cross-encoder; GraphRAG (Edge và cộng sự, 2024); Leiden; RAGAS.
- Mô hình cho tiếng Việt: PhoBERT, ViT5, BARTpho; embedding đa ngữ bge-m3.

## 3. Dữ liệu
- Lĩnh vực, các chủ đề con, nguồn thu thập (bảng tóm tắt từ `data/sources.csv`).
- Thống kê (`data/processed/corpus_report.json`): [số tài liệu], [số tài liệu bị loại + lý do], [số trang],
  [số ký tự], [số chunk].
- Quy trình làm sạch (sơ đồ) + 1 ví dụ trang PDF trước / sau làm sạch.
- Bộ câu hỏi: [tổng số câu], [single-hop / multi-hop / global], quy tắc viết và kiểm tra chéo.

## 4. Phương pháp
- Kiến trúc chung (luồng offline / online), điểm dùng chung để so sánh công bằng.
- 4.1 Naive RAG — chunking 512/50, bge-m3, FAISS, top-5.
- 4.2 RAG + Re-ranking — top-50 → bge-reranker-v2-m3 → top-5.
- 4.3 GraphRAG
  - Trích xuất: schema 9 loại thực thể / 12 loại quan hệ, prompt, chuẩn hoá, cache.
  - Thống kê đồ thị (`python -m src.cli stats`): [số thực thể], [số quan hệ], [tỉ lệ quan hệ bị loại `drop_rate`],
    [số cụm].
  - Local search: nối thực thể, đường đi, xếp hạng (các điểm cộng), ngữ cảnh.
  - Global search: map-reduce trên tóm tắt cụm.
- Cấu hình thực nghiệm: LLM [provider/model], model trích xuất [EXTRACT_MODEL], giám khảo RAGAS [JUDGE_MODEL],
  temperature, phần cứng.

## 5. Thực nghiệm và kết quả
- Bảng chính: `results/summary.md` (dòng "all" của mỗi phương pháp).
- Bảng theo loại câu hỏi (single-hop / multi-hop / global) — chỗ thể hiện ưu thế của GraphRAG.
- Biểu đồ chất lượng và latency (tab "Kết quả đánh giá" trong app).
- Chi phí: [số lượt gọi LLM để dựng đồ thị], [thời gian dựng], [latency trung bình mỗi phương pháp].
- So sánh RAGAS với chấm tay: hai cách chấm khớp nhau đến đâu → trả lời câu hỏi (ii).

## 6. Phân tích lỗi
- 4–6 ca điển hình theo bảng E1–E6 (docs/HUONG_DAN.md mục 7), mỗi ca: câu hỏi → bước truy hồi → câu trả lời sai → nguyên nhân.
- Ca GraphRAG thắng Naive RAG và ca GraphRAG thua (nói cả hai chiều).

## 7. Kết luận
- Trả lời lần lượt 3 câu hỏi nghiên cứu bằng số liệu.
- Hạn chế: kho tài liệu nhỏ, bộ câu hỏi tự xây dựng, LLM giám khảo có thể sai, GraphRAG nhận nhiều ngữ cảnh hơn.
- Hướng phát triển: hybrid search (BM25 + vector), đồ thị lớn hơn, fine-tune embedding cho tiếng Việt.

## Phụ lục
- Prompt trích xuất (`src/graph/extract.py`), prompt trả lời (`src/pipelines/base.py`).
- Hướng dẫn chạy lại toàn bộ (README).
