"""Chạy các lệnh CLI từ đầu tới cuối trên kho mẫu (embedding giả lập, không có LLM)."""
import json

import pytest

from src import config
from src.cli import main


def test_quy_trinh_day_du_tren_kho_mau(capsys):
    main(["prepare", "--sample"])
    assert config.CHUNKS_FILE.exists() and config.CORPUS_REPORT.exists()
    report = json.loads(config.CORPUS_REPORT.read_text(encoding="utf-8"))
    assert report["summary"]["documents_used"] == 7

    main(["index"])
    assert json.loads((config.INDEX_DIR / "meta.json").read_text(encoding="utf-8"))["embedding_model"] == "hash-512"

    main(["build-graph", "--dry-run"])
    assert "llm_calls" in capsys.readouterr().out

    main(["build-graph", "--sample"])
    main(["communities", "--no-llm"])
    assert config.COMMUNITIES_FILE.exists()

    capsys.readouterr()
    main(["ask", "Tổ chức nào phát triển mô hình mà PhoBERT dựa trên?", "--retrieval-only", "--method", "graph"])
    out = capsys.readouterr().out
    assert "PhoBERT --(sử dụng)--> RoBERTa; Facebook AI --(đề xuất)--> RoBERTa" in out

    main(["evaluate", "--questions", str(config.SAMPLE_QUESTIONS), "--retrieval-only"])
    assert (config.RESULTS_DIR / "answers.jsonl").exists() and (config.RESULTS_DIR / "summary.md").exists()
    assert "| GraphRAG | multi-hop |" in capsys.readouterr().out

    main(["summarize"])
    main(["stats"])
    assert "entities: 81" in capsys.readouterr().out

    main(["evaluate", "--questions", str(config.SAMPLE_QUESTIONS), "--retrieval-only", "--methods", "graph",
          "--ids", "g01, s02"])
    rows = [json.loads(line) for line in (config.RESULTS_DIR / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(r["question_id"] for r in rows) == ["g01", "s02"]
    with pytest.raises(SystemExit, match="g99"):
        main(["evaluate", "--questions", str(config.SAMPLE_QUESTIONS), "--retrieval-only", "--ids", "g01,g99"])


def test_lenh_can_llm_bao_loi_khi_chua_cau_hinh():
    main(["prepare", "--sample"])
    main(["index"])
    with pytest.raises(SystemExit, match="LLM_PROVIDER"):
        main(["ask", "PhoBERT là gì?"])
    with pytest.raises(SystemExit, match="LLM_PROVIDER"):
        main(["build-graph"])


def test_demo_offline_ghi_vao_thu_muc_rieng(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    main(["demo", "--offline"])
    assert (tmp_path / "data" / "demo" / "results" / "summary.json").exists()
    assert "--retrieval-only" in capsys.readouterr().out
