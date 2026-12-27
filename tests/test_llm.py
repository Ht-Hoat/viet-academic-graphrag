"""src/llm.py: chọn nhà cung cấp qua cấu hình, cache model, thử lại, giãn nhịp, đọc JSON — không gọi mạng."""
import sys
import types

import pytest

from src import config, llm
from src.llm import LLMNotConfigured, call_llm, get_llm, parse_json
from tests.fakes import FakeLLM


@pytest.fixture
def fake_groq(monkeypatch):
    created = []

    class ChatGroq:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.model_name = kwargs["model"]
            created.append(self)

    monkeypatch.setitem(sys.modules, "langchain_groq", types.SimpleNamespace(ChatGroq=ChatGroq))
    config.LLM_PROVIDER, config.LLM_MODEL, config.LLM_API_KEY = "groq", "model-a", "key-123"
    return created


class FakeClock:
    """Thay module time trong src.llm: sleep chỉ cộng giờ ảo nên test không phải chờ thật."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_chua_cau_hinh_thi_bao_loi_ro_rang():
    assert not llm.is_configured()
    with pytest.raises(LLMNotConfigured, match="LLM_PROVIDER"):
        get_llm()
    config.LLM_PROVIDER = "groq"
    with pytest.raises(LLMNotConfigured, match="LLM_MODEL"):
        get_llm()
    config.LLM_MODEL = "model-a"
    with pytest.raises(LLMNotConfigured, match="GROQ_API_KEY"):
        get_llm()


def test_get_llm_cache_theo_model_va_temperature(fake_groq):
    assert get_llm() is get_llm()
    extract = get_llm("model-b", temperature=0)
    assert extract is not get_llm()
    assert extract.kwargs == {"model": "model-b", "temperature": 0, "api_key": "key-123", "timeout": 60}
    assert len(fake_groq) == 2


def test_key_rieng_cua_nha_cung_cap(fake_groq, monkeypatch):
    config.LLM_API_KEY = ""
    monkeypatch.setenv("GROQ_API_KEY", "key-from-env")
    assert llm.is_configured()
    assert get_llm().kwargs["api_key"] == "key-from-env"


def test_thieu_thu_vien_cua_nha_cung_cap(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_openai", None)  # import sẽ ném ImportError
    config.LLM_PROVIDER, config.LLM_MODEL, config.LLM_API_KEY = "openai", "gpt-x", "k"
    with pytest.raises(LLMNotConfigured, match="pip install langchain-openai"):
        get_llm()


def test_openai_nhan_base_url(monkeypatch):
    class ChatOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "langchain_openai", types.SimpleNamespace(ChatOpenAI=ChatOpenAI))
    config.LLM_PROVIDER, config.LLM_MODEL, config.LLM_API_KEY = "openai", "some/model", "k"
    config.LLM_BASE_URL = "https://example.test/v1"
    assert get_llm().kwargs["base_url"] == "https://example.test/v1"


@pytest.mark.parametrize("model, expected", [
    ("gpt-4o-mini", 0), ("o4-mini", 1), ("o3", 1), ("gpt-5-mini", 1), ("openai/o4-mini", 1)])
def test_model_suy_luan_cua_openai_chi_nhan_temperature_mac_dinh(monkeypatch, model, expected):
    class ChatOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "langchain_openai", types.SimpleNamespace(ChatOpenAI=ChatOpenAI))
    config.LLM_PROVIDER, config.LLM_MODEL, config.LLM_API_KEY = "openai", model, "k"
    assert get_llm(temperature=0).kwargs["temperature"] == expected


def test_call_llm_thu_lai_voi_backoff(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(llm, "time", clock)
    fake = FakeLLM(default="xong", fail_times=2)
    assert call_llm(fake, "p", retries=3, backoff=2.0) == "xong"
    assert len(fake.calls) == 3 and clock.sleeps == [2.0, 4.0]


def test_call_llm_het_luot_thi_nem_loi():
    fake = FakeLLM(fail_times=10)
    with pytest.raises(RuntimeError, match="429"):
        call_llm(fake, "p", retries=1)
    assert len(fake.calls) == 2


def test_throttle_gian_deu_theo_request_moi_phut(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(llm, "time", clock)
    monkeypatch.setattr(llm, "_last_call", 0.0)
    config.LLM_REQUESTS_PER_MINUTE = 30  # 2 giây / lượt
    for _ in range(4):
        call_llm(FakeLLM(default="ok"), "p", throttle=True)
    assert clock.sleeps == pytest.approx([2.0, 2.0, 2.0])


def test_noi_dung_dang_danh_sach_cac_phan():
    class Parts:
        def invoke(self, prompt):
            return types.SimpleNamespace(content=[{"type": "text", "text": "xin "}, {"type": "text", "text": "chào"}])

    assert call_llm(Parts(), "p") == "xin chào"


def test_parse_json():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Kết quả [1, 2] là: {"a": {"b": 2}} hết.') == {"a": {"b": 2}}
    assert parse_json('{"entities": [["PhoBERT", "METHOD"]]}')["entities"] == [["PhoBERT", "METHOD"]]
    assert parse_json("không có json") is None
    assert parse_json(None) is None
