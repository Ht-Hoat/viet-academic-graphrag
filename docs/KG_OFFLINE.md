# Phân tích đồ thị ngoại tuyến

Chạy từ gốc dự án trong môi trường Python đã cài `requirements.txt`. Hai lệnh đầu chỉ cần 843 đơn vị trích xuất trong `data/graph/extractions.jsonl` và bảng quy tắc đi kèm.

```powershell
python resolve_entities.py
python graph_structure.py
```

## Tạo dữ liệu cho trang đồ thị và cập nhật tăng dần

Nếu đã có `results/kg/chunks.jsonl` đúng SHA-256 bên dưới, chuyển đến bước dựng trang. Nếu chưa có, chuẩn bị PDF trong `data/pdfs/` theo [hướng dẫn tái lập](TAI_LAP.md). Bộ đã kiểm chứng gồm 32 PDF trong `data/sources.csv`, trừ `ne08_trich_xuat_tu_khoa.pdf` và `pl11_hoc_sau_phan_loai_jmst.pdf` trong danh mục 34 tệp. Với thiết lập mặc định, `prepare` bỏ qua 4 PDF và tạo 2.723 đoạn từ 28 PDF còn lại.

Chạy ngoại tuyến trong PowerShell. Tham số `--data-dir` giữ dữ liệu tạo lại tách khỏi dữ liệu truy hồi. Nếu mã băm khác, kiểm tra lại bộ PDF và cấu hình trước khi tiếp tục.

```powershell
$env:CHUNK_SIZE = '512'
$env:CHUNK_OVERLAP = '50'
python -m src.cli --data-dir results/kg prepare --input data/pdfs
if ($LASTEXITCODE -ne 0) { throw 'prepare thất bại' }
$chunks = 'results/kg/processed/chunks.jsonl'
$expected = '80E302AE4DB828D862A82898F1DEAE4E4BD42B5FD372211592BB7CE6580954CD'
if ((Get-FileHash -LiteralPath $chunks -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) { throw 'SHA-256 không khớp' }
Copy-Item -LiteralPath $chunks -Destination results/kg/chunks.jsonl
```

Dựng trang và chạy thử cập nhật tăng dần bằng hai lệnh sau.

```powershell
python build_viewer.py
python incremental.py
```

Mọi đầu ra nằm trong results/kg/ đã bị Git bỏ qua. Giữ kín chunks.jsonl và graph.html vì chứa toàn văn và thông tin liên hệ. Mở graph.html bằng Chrome hoặc Edge, tìm tên hoặc bí danh, chọn cạnh để xem đoạn gốc. Các đoạn được gán theo đơn vị trích xuất, có thể không chứng minh quan hệ.

- before.json và after.json dùng trích dẫn cấp đơn vị. Xem mapping.csv để kiểm tra 167 lượt gộp theo er_rules.csv và loops.json để xem 15 cạnh tự nối đã loại.
- structure.md, structure.json và degrees.svg so sánh hai đồ thị.
- incremental.Index hỗ trợ thêm đơn vị trong bộ nhớ. incremental.py giữ lại ba tài liệu rồi thêm lần lượt, kiểm tra thêm trùng và đối chiếu với dựng lại toàn bộ sau mỗi bước. Xem incremental_times.json và incremental_graph.json.

Không dùng các đầu ra này thay đồ thị truy hồi. Thử nghiệm trước ghi nhận recall Local giảm từ 0,5084 xuống 0,4912 sau hợp nhất. Các lệnh trên không cập nhật chỉ mục hoặc gọi dịch vụ.

Chạy `python -m pytest -q` để kiểm tra mã Python. Khi thiếu `results/kg/chunks.jsonl`, pytest bỏ qua kiểm thử phát lại toàn kho.

Playwright là phụ thuộc tùy chọn, chỉ cần cho kiểm thử tự động trang đã dựng bằng `node tests/test_viewer.cjs`. Bước này cần Node.js, gói npm `playwright` và Google Chrome. Có thể tạo và mở trang thủ công mà không cần Playwright.
