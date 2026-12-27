# Kết quả chấm tay của nhóm

Dòng chưa có điểm: {'cham_nguoi_1.xlsx': 3, 'cham_nguoi_3.xlsx': 2}
Chấm chéo: 64 dòng, trùng nhau 68.8%, kappa 0.355

Dòng hai người chấm lệch (lấy trung bình): 20
- s035 A: cham_nguoi_1.xlsx=0.5, cham_nguoi_2.xlsx=1
- s035 B: cham_nguoi_1.xlsx=0.5, cham_nguoi_2.xlsx=1
- s035 C: cham_nguoi_1.xlsx=0.5, cham_nguoi_2.xlsx=1
- s035 D: cham_nguoi_1.xlsx=0.5, cham_nguoi_2.xlsx=1
- s035 E: cham_nguoi_1.xlsx=0.5, cham_nguoi_2.xlsx=1
- g003 A: cham_nguoi_1.xlsx=0, cham_nguoi_4.xlsx=0.5
- g003 B: cham_nguoi_1.xlsx=0, cham_nguoi_4.xlsx=0.5
- g003 F: cham_nguoi_1.xlsx=0.5, cham_nguoi_4.xlsx=0
- s029 B: cham_nguoi_2.xlsx=0.5, cham_nguoi_3.xlsx=1
- s029 C: cham_nguoi_2.xlsx=0.5, cham_nguoi_3.xlsx=1
- g011 A: cham_nguoi_2.xlsx=0.5, cham_nguoi_3.xlsx=1
- g011 B: cham_nguoi_2.xlsx=0.5, cham_nguoi_3.xlsx=1
- g011 D: cham_nguoi_2.xlsx=0.5, cham_nguoi_3.xlsx=1
- g011 F: cham_nguoi_2.xlsx=0.5, cham_nguoi_3.xlsx=1
- m008 D: cham_nguoi_3.xlsx=0, cham_nguoi_4.xlsx=0.5
- m019 A: cham_nguoi_3.xlsx=1, cham_nguoi_4.xlsx=0.5
- m019 B: cham_nguoi_3.xlsx=1, cham_nguoi_4.xlsx=0.5
- g007 B: cham_nguoi_3.xlsx=0, cham_nguoi_4.xlsx=0.5
- g007 F: cham_nguoi_3.xlsx=0, cham_nguoi_4.xlsx=0.5
- g010 B: cham_nguoi_3.xlsx=1, cham_nguoi_4.xlsx=0.5

Điểm trung bình (đúng 1, một phần 0,5, sai 0) có trọng số, 73 câu đủ điểm:

| Phương pháp | all | single-hop | multi-hop | global |
|---|---|---|---|---|
| Re-ranking 30 (vector) | 0.509 | 0.609 | 0.440 | 0.385 |
| RAG + Re-ranking | 0.506 | 0.584 | 0.430 | 0.500 |
| Re-ranking 50 + đồ thị 10 | 0.506 | 0.584 | 0.430 | 0.500 |
| Re-ranking 30 (vector + đồ thị + quan hệ) | 0.457 | 0.548 | 0.380 | 0.404 |
| GraphRAG (lọc từ chung) | 0.414 | 0.512 | 0.278 | 0.596 |
| Naive RAG | 0.384 | 0.512 | 0.274 | 0.308 |
| GraphRAG | 0.359 | 0.500 | 0.215 | 0.385 |

| So sánh | Loại câu | Chênh lệch | KTC 95% | p | Hơn / thua (câu) |
|---|---|---|---|---|---|
| RAG + Re-ranking − Naive RAG | tất cả | +0.122 | [+0.057; +0.194] | 0.0003 | 22 / 4 |
| RAG + Re-ranking − Naive RAG | multi-hop | +0.156 | [+0.070; +0.246] | 0.0016 | 16 / 3 |
| GraphRAG − Naive RAG | tất cả | -0.025 | [-0.080; +0.029] | 0.4135 | 9 / 8 |
| GraphRAG − Naive RAG | multi-hop | -0.059 | [-0.144; +0.018] | 0.2621 | 4 / 6 |
| RAG + Re-ranking − GraphRAG | tất cả | +0.147 | [+0.070; +0.226] | 0.0003 | 22 / 6 |
| RAG + Re-ranking − GraphRAG | multi-hop | +0.216 | [+0.109; +0.326] | 0.0002 | 16 / 2 |
| GraphRAG (lọc từ chung) − GraphRAG | tất cả | +0.055 | [+0.000; +0.112] | 0.0876 | 9 / 5 |
| GraphRAG (lọc từ chung) − GraphRAG | multi-hop | +0.064 | [-0.001; +0.140] | 0.1591 | 5 / 2 |
| Re-ranking 30 (vector) − RAG + Re-ranking | tất cả | +0.003 | [-0.027; +0.037] | 1.0000 | 2 / 2 |
| Re-ranking 30 (vector) − RAG + Re-ranking | multi-hop | +0.009 | [-0.017; +0.053] | 1.0000 | 1 / 1 |
| Re-ranking 50 + đồ thị 10 − RAG + Re-ranking | tất cả | +0.000 | [+0.000; +0.000] | 1.0000 | 0 / 0 |
| Re-ranking 50 + đồ thị 10 − RAG + Re-ranking | multi-hop | +0.000 | [+0.000; +0.000] | 1.0000 | 0 / 0 |
| Re-ranking 30 (vector + đồ thị + quan hệ) − Re-ranking 30 (vector) | tất cả | -0.052 | [-0.105; -0.003] | 0.0595 | 4 / 10 |
| Re-ranking 30 (vector + đồ thị + quan hệ) − Re-ranking 30 (vector) | multi-hop | -0.060 | [-0.141; +0.019] | 0.2107 | 2 / 7 |
