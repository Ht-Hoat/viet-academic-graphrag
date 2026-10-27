"""Kết quả trích xuất dựng sẵn cho kho tài liệu mẫu (data/sample_corpus) — dựng đồ thị mẫu không cần gọi LLM.

Viết theo đúng định dạng LLM trả về, cố ý có cả nhãn bị động, tiền tố "mô hình", sai hoa/thường, nhãn đồng nghĩa
("dựa_trên") để đi qua cùng bước làm sạch như dữ liệu thật. Chỉ để chạy thử, không dùng làm kết quả thực nghiệm.
"""
from collections import defaultdict

from src.data.chunker import Chunk

SAMPLE_EXTRACTIONS = {
    "01_transformer_bert_roberta.txt": {
        "entities": [
            ["Transformer", "METHOD"], ["Vaswani và cộng sự", "PERSON"], ["Google", "ORG"],
            ["self-attention", "CONCEPT"], ["LSTM", "METHOD"], ["BERT", "METHOD"], ["Devlin và cộng sự", "PERSON"],
            ["Google AI Language", "ORGANIZATION"], ["Masked Language Model", "METHOD"],
            ["Next Sentence Prediction", "METHOD"], ["RoBERTa", "MODEL"], ["Liu và cộng sự", "PERSON"],
            ["Facebook AI", "ORG"], ["GLUE", "BENCHMARK"], ["XLM-R", "METHOD"], ["Conneau và cộng sự", "PERSON"],
            ["CommonCrawl", "DATASET"], ["mBERT", "METHOD"],
        ],
        "relations": [
            ["Vaswani và cộng sự", "đề_xuất", "Transformer"], ["Vaswani và cộng sự", "thuộc_về", "Google"],
            ["Transformer", "sử_dụng", "self-attention"], ["Transformer", "so_sánh_với", "LSTM"],
            ["BERT", "được_đề_xuất_bởi", "Devlin và cộng sự"], ["Devlin và cộng sự", "thuộc_về", "Google AI Language"],
            ["BERT", "sử_dụng", "kiến trúc Transformer"], ["BERT", "sử_dụng", "Masked Language Model"],
            ["BERT", "sử_dụng", "Next Sentence Prediction"], ["RoBERTa", "cải_tiến", "BERT"],
            ["Liu và cộng sự", "đề_xuất", "RoBERTa"], ["Liu và cộng sự", "thuộc_về", "Facebook AI"],
            ["Facebook AI", "đề_xuất", "RoBERTa"], ["RoBERTa", "đánh_giá_trên", "GLUE"],
            ["XLM-R", "dựa_trên", "RoBERTa"], ["Conneau và cộng sự", "đề_xuất", "XLM-R"],
            ["Facebook AI", "đề_xuất", "XLM-R"], ["XLM-R", "huấn_luyện_trên", "CommonCrawl"],
            ["Google", "đề_xuất", "mBERT"],
        ],
    },
    "02_phobert.txt": {
        "entities": [
            ["PhoBERT", "METHOD"], ["Nguyễn Quốc Đạt", "PERSON"], ["Nguyễn Tuấn Anh", "PERSON"],
            ["VinAI Research", "ORG"], ["PhoBERT-base", "METHOD"], ["PhoBERT-large", "METHOD"],
            ["RoBERTa", "METHOD"], ["Wikipedia tiếng Việt", "DATASET"], ["RDRSegmenter", "TOOL"],
            ["VnCoreNLP", "TOOLKIT"], ["tách từ", "TASK"], ["gán nhãn từ loại", "TASK"],
            ["phân tích cú pháp phụ thuộc", "TASK"], ["nhận dạng thực thể", "TASK"],
            ["suy luận ngôn ngữ tự nhiên", "TASK"], ["XLM-R", "METHOD"], ["XNLI", "DATASET"],
        ],
        "relations": [
            ["VinAI Research", "đề_xuất", "PhoBERT"], ["Nguyễn Quốc Đạt", "tác_giả_của", "PhoBERT"],
            ["Nguyễn Tuấn Anh", "tác_giả_của", "PhoBERT"], ["Nguyễn Quốc Đạt", "thuộc_về", "VinAI Research"],
            ["Nguyễn Tuấn Anh", "thuộc_về", "VinAI Research"], ["PhoBERT-base", "là_một", "PhoBERT"],
            ["PhoBERT-large", "là_một", "PhoBERT"], ["mô hình PhoBERT", "dựa_trên", "RoBERTa"],
            ["PhoBERT", "huấn_luyện_trên", "Wikipedia tiếng Việt"], ["PhoBERT", "sử_dụng", "RDRSegmenter"],
            ["RDRSegmenter", "thành_phần_của", "VnCoreNLP"], ["RDRSegmenter", "giải_quyết", "tách từ"],
            ["PhoBERT", "giải_quyết", "gán nhãn từ loại"], ["PhoBERT", "giải_quyết", "phân tích cú pháp phụ thuộc"],
            ["PhoBERT", "giải_quyết", "nhận dạng thực thể"], ["PhoBERT", "giải_quyết", "suy luận ngôn ngữ tự nhiên"],
            ["PhoBERT", "so_sánh_với", "XLM-R"], ["PhoBERT", "đánh_giá_trên", "XNLI"],
        ],
    },
    "03_tach_tu_vncorenlp.txt": {
        "entities": [
            ["tách từ", "TASK"], ["VnCoreNLP", "TOOL"], ["Vũ Thanh và cộng sự", "PERSON"], ["RDRSegmenter", "TOOL"],
            ["Ripple Down Rules", "METHOD"], ["underthesea", "LIBRARY"], ["pyvi", "TOOL"],
            ["gán nhãn từ loại", "TASK"], ["nhận dạng thực thể", "TASK"], ["phân tích cú pháp phụ thuộc", "TASK"],
            ["PhoBERT", "METHOD"],
        ],
        "relations": [
            ["Vũ Thanh và cộng sự", "đề_xuất", "VnCoreNLP"], ["VnCoreNLP", "giải_quyết", "tách từ"],
            ["VnCoreNLP", "giải_quyết", "gán nhãn từ loại"], ["VnCoreNLP", "giải_quyết", "nhận dạng thực thể"],
            ["VnCoreNLP", "giải_quyết", "phân tích cú pháp phụ thuộc"], ["VnCoreNLP", "bao_gồm", "RDRSegmenter"],
            ["RDRSegmenter", "sử_dụng", "Ripple Down Rules"], ["RDRSegmenter", "giải_quyết", "tách từ"],
            ["underthesea", "giải_quyết", "tách từ"], ["pyvi", "giải_quyết", "tách từ"],
            ["PhoBERT", "sử_dụng", "RDRSegmenter"],
        ],
    },
    "04_nhan_dang_thuc_the.txt": {
        "entities": [
            ["nhận dạng thực thể", "TASK"], ["VLSP", "ORG"], ["VLSP 2016", "DATASET"], ["CRF", "METHOD"],
            ["BiLSTM-CRF", "METHOD"], ["PhoBERT", "METHOD"], ["PhoNER_COVID19", "DATASET"],
            ["VinAI Research", "ORG"], ["XLM-R", "METHOD"], ["F1", "METRIC"],
        ],
        "relations": [
            ["VLSP", "đề_xuất", "VLSP 2016"], ["VLSP 2016", "giải_quyết", "nhận dạng thực thể"],
            ["CRF", "giải_quyết", "nhận dạng thực thể"], ["BiLSTM-CRF", "sử_dụng", "CRF"],
            ["BiLSTM-CRF", "giải_quyết", "nhận dạng thực thể"], ["PhoBERT", "giải_quyết", "nhận dạng thực thể"],
            ["PhoNER_COVID19", "được_công_bố_bởi", "VinAI Research"],
            ["PhoNER_COVID19", "giải_quyết", "nhận dạng thực thể"], ["PhoBERT", "đánh_giá_trên", "PhoNER_COVID19"],
            ["PhoBERT", "so_sánh_với", "XLM-R"], ["nhận dạng thực thể", "đánh_giá_trên", "F1"],
        ],
    },
    "05_hoi_dap_viquad.txt": {
        "entities": [
            ["đọc hiểu máy", "TASK"], ["UIT-ViQuAD", "DATASET"], ["Nguyễn Văn Kiệt và cộng sự", "PERSON"],
            ["Trường Đại học Công nghệ Thông tin", "ORG"], ["Đại học Quốc gia TP. Hồ Chí Minh", "ORG"],
            ["Wikipedia tiếng Việt", "DATASET"], ["SQuAD", "DATASET"], ["Exact Match", "METRIC"], ["F1", "METRIC"],
            ["mBERT", "METHOD"], ["XLM-R", "METHOD"], ["RAG", "METHOD"],
        ],
        "relations": [
            ["Nguyễn Văn Kiệt và cộng sự", "đề_xuất", "UIT-ViQuAD"],
            ["Nguyễn Văn Kiệt và cộng sự", "thuộc_về", "Trường Đại học Công nghệ Thông tin"],
            ["Trường Đại học Công nghệ Thông tin", "thuộc_về", "Đại học Quốc gia TP. Hồ Chí Minh"],
            ["UIT-ViQuAD", "giải_quyết", "đọc hiểu máy"], ["UIT-ViQuAD", "sử_dụng", "Wikipedia tiếng Việt"],
            ["UIT-ViQuAD", "so_sánh_với", "SQuAD"], ["đọc hiểu máy", "đánh_giá_trên", "Exact Match"],
            ["đọc hiểu máy", "đánh_giá_trên", "F1"], ["mBERT", "đánh_giá_trên", "UIT-ViQuAD"],
            ["XLM-R", "đánh_giá_trên", "UIT-ViQuAD"], ["RAG", "so_sánh_với", "đọc hiểu máy"],
        ],
    },
    "06_tom_tat_vit5_bartpho.txt": {
        "entities": [
            ["tóm tắt văn bản", "TASK"], ["ViT5", "METHOD"], ["Phan Long và cộng sự", "PERSON"], ["VietAI", "ORG"],
            ["T5", "METHOD"], ["Google", "ORG"], ["CC100", "DATASET"], ["nhận dạng thực thể", "TASK"],
            ["BARTpho", "METHOD"], ["VinAI Research", "ORG"], ["BART", "METHOD"], ["Facebook AI", "ORG"],
            ["BARTpho-syllable", "METHOD"], ["BARTpho-word", "METHOD"], ["VietNews", "DATASET"],
            ["Wikilingua", "DATASET"], ["ROUGE", "METRIC"], ["Transformer", "METHOD"],
        ],
        "relations": [
            ["VietAI", "đề_xuất", "ViT5"], ["Phan Long và cộng sự", "tác_giả_của", "ViT5"],
            ["Phan Long và cộng sự", "thuộc_về", "VietAI"], ["ViT5", "dựa_trên", "T5"], ["Google", "đề_xuất", "T5"],
            ["ViT5", "huấn_luyện_trên", "CC100"], ["ViT5", "giải_quyết", "tóm tắt văn bản"],
            ["ViT5", "giải_quyết", "nhận dạng thực thể"], ["ViT5", "đánh_giá_trên", "VietNews"],
            ["ViT5", "đánh_giá_trên", "Wikilingua"], ["ViT5", "so_sánh_với", "BARTpho"],
            ["BARTpho", "được_phát_triển_bởi", "VinAI Research"], ["BARTpho", "dựa_trên", "BART"],
            ["Facebook AI", "đề_xuất", "BART"], ["BARTpho-syllable", "là_một", "BARTpho"],
            ["BARTpho-word", "là_một", "BARTpho"], ["BARTpho", "giải_quyết", "tóm tắt văn bản"],
            ["tóm tắt văn bản", "đánh_giá_trên", "ROUGE"], ["T5", "sử_dụng", "Transformer"],
        ],
    },
    "07_rag_graphrag_ragas.txt": {
        "entities": [
            ["RAG", "METHOD"], ["Lewis và cộng sự", "PERSON"], ["Facebook AI", "ORG"], ["bge-m3", "METHOD"],
            ["BAAI", "ORG"], ["FAISS", "TOOL"], ["re-ranking", "METHOD"], ["cross-encoder", "METHOD"],
            ["GraphRAG", "METHOD"], ["Edge và cộng sự", "PERSON"], ["Microsoft", "ORG"], ["Leiden", "ALGORITHM"],
            ["đồ thị tri thức", "CONCEPT"], ["RAGAS", "FRAMEWORK"], ["Es và cộng sự", "PERSON"],
            ["faithfulness", "METRIC"], ["answer relevancy", "METRIC"], ["context precision", "METRIC"],
            ["context recall", "METRIC"],
        ],
        "relations": [
            ["Lewis và cộng sự", "đề_xuất", "RAG"], ["Lewis và cộng sự", "thuộc_về", "Facebook AI"],
            ["RAG", "sử_dụng", "bge-m3"], ["BAAI", "phát_triển", "bge-m3"], ["RAG", "sử_dụng", "FAISS"],
            ["re-ranking", "cải_tiến", "RAG"], ["re-ranking", "sử_dụng", "cross-encoder"],
            ["GraphRAG", "proposed_by", "Edge và cộng sự"], ["Edge và cộng sự", "thuộc_về", "Microsoft"],
            ["Microsoft", "đề_xuất", "GraphRAG"], ["GraphRAG", "sử_dụng", "đồ thị tri thức"],
            ["GraphRAG", "sử_dụng", "thuật toán Leiden"], ["GraphRAG", "cải_tiến", "RAG"],
            ["Es và cộng sự", "đề_xuất", "RAGAS"], ["faithfulness", "thành_phần_của", "RAGAS"],
            ["answer relevancy", "thành_phần_của", "RAGAS"], ["context precision", "thành_phần_của", "RAGAS"],
            ["context recall", "thành_phần_của", "RAGAS"],
        ],
    },
}


def sample_unit_results(chunks: list[Chunk]) -> list[tuple[list[Chunk], dict]]:
    """Mỗi tài liệu mẫu là một đơn vị trích xuất, kèm kết quả dựng sẵn (bỏ qua file không có trong SAMPLE_EXTRACTIONS)."""
    by_source = defaultdict(list)
    for chunk in chunks:
        by_source[chunk.source].append(chunk)
    return [(units, SAMPLE_EXTRACTIONS[source]) for source, units in by_source.items() if source in SAMPLE_EXTRACTIONS]
