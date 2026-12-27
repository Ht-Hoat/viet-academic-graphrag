"""Gọi LLM qua API. Đổi nhà cung cấp chỉ bằng .env (LLM_PROVIDER + LLM_MODEL), không phải sửa code.

    groq    — gói langchain-groq          key: LLM_API_KEY hoặc GROQ_API_KEY
    openai  — gói langchain-openai        key: LLM_API_KEY hoặc OPENAI_API_KEY
              (đặt thêm LLM_BASE_URL để dùng dịch vụ tương thích OpenAI, VD OpenRouter)
    gemini  — gói langchain-google-genai  key: LLM_API_KEY hoặc GOOGLE_API_KEY

Ngoài khởi tạo model, file này lo: thử lại khi lỗi (VD 429), giãn nhịp theo giới hạn request/phút,
và đọc JSON từ output của LLM.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import re
import threading
import time

from src import config

# provider → (module, class, biến môi trường chứa key, gói pip, tên tham số key của class)
PROVIDERS = {
    "groq": ("langchain_groq", "ChatGroq", "GROQ_API_KEY", "langchain-groq", "api_key"),
    "openai": ("langchain_openai", "ChatOpenAI", "OPENAI_API_KEY", "langchain-openai", "api_key"),
    "gemini": ("langchain_google_genai", "ChatGoogleGenerativeAI", "GOOGLE_API_KEY", "langchain-google-genai",
               "google_api_key"),
}

_llm_cache = {}
_cache_lock = threading.Lock()
_rate_lock = threading.Lock()
_last_call = 0.0
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
# Model "suy luận" của OpenAI (o1, o3, o4-mini, gpt-5…) chỉ nhận temperature mặc định là 1, gửi giá trị khác bị lỗi 400
_FIXED_TEMPERATURE = re.compile(r"^(o\d|gpt-5)", re.IGNORECASE)


class LLMNotConfigured(RuntimeError):
    """Chưa chọn LLM trong .env — các lệnh cần sinh câu trả lời sẽ báo lỗi này kèm hướng dẫn."""


def api_key_for(provider: str) -> str:
    if config.LLM_API_KEY:
        return config.LLM_API_KEY
    spec = PROVIDERS.get(provider)
    return os.getenv(spec[2], "").strip() if spec else ""


def is_configured(model: str | None = None) -> bool:
    """Đã đủ provider + model + key để gọi LLM chưa (không gọi mạng)."""
    provider = config.LLM_PROVIDER
    return provider in PROVIDERS and bool(model or config.LLM_MODEL) and bool(api_key_for(provider))


def describe() -> str:
    if not is_configured():
        return "chưa cấu hình LLM"
    return f"{config.LLM_PROVIDER} / {config.LLM_MODEL}"


def get_llm(model: str | None = None, temperature: float | None = None, provider: str | None = None):
    """Trả chat model dùng chung — cùng (provider, model, temperature) thì nhận lại đúng object cũ.

    Cache theo bộ tham số chứ không giữ một instance duy nhất: bước trích xuất có thể dùng EXTRACT_MODEL với
    temperature=0 trong khi bước trả lời dùng LLM_MODEL.
    """
    provider = (provider or config.LLM_PROVIDER).lower()
    model = model or config.LLM_MODEL
    temperature = config.LLM_TEMPERATURE if temperature is None else temperature
    if provider not in PROVIDERS:
        raise LLMNotConfigured(
            f"LLM_PROVIDER='{provider}' chưa hợp lệ — đặt một trong {', '.join(PROVIDERS)} trong file .env")
    if not model:
        raise LLMNotConfigured("Chưa đặt LLM_MODEL trong file .env (tên model của nhà cung cấp đã chọn)")
    key = api_key_for(provider)
    if not key:
        raise LLMNotConfigured(f"Chưa có API key — đặt LLM_API_KEY hoặc {PROVIDERS[provider][2]} trong file .env")

    cache_key = (provider, model, temperature)
    with _cache_lock:
        if cache_key not in _llm_cache:
            _llm_cache[cache_key] = _create(provider, model, temperature, key)
        return _llm_cache[cache_key]


def fixed_temperature(model: str) -> bool:
    """Model chỉ chạy với temperature mặc định (1) — bỏ tiền tố nhà cung cấp kiểu "openai/o4-mini" của OpenRouter."""
    return bool(_FIXED_TEMPERATURE.match(model.rsplit("/", 1)[-1]))


def _create(provider: str, model: str, temperature: float, key: str):
    module_name, class_name, _, package, key_param = PROVIDERS[provider]
    try:
        module = __import__(module_name, fromlist=[class_name])
    except ImportError as exc:
        raise LLMNotConfigured(f"Chưa cài thư viện cho provider '{provider}': pip install {package}") from exc
    if provider == "openai" and fixed_temperature(model):
        temperature = 1  # không có chế độ temperature=0 → trích xuất/chấm điểm kém ổn định hơn giữa các lần chạy
    kwargs = {"model": model, "temperature": temperature, key_param: key, "timeout": 60}
    if provider == "openai" and config.LLM_BASE_URL:
        kwargs["base_url"] = config.LLM_BASE_URL
    return getattr(module, class_name)(**kwargs)


def model_name(llm) -> str:
    """Tên model của một chat model LangChain (để khoá cache trích xuất theo model)."""
    for attr in ("model_name", "model"):
        value = getattr(llm, attr, None)
        if isinstance(value, str) and value:
            return value
    return type(llm).__name__


def _wait_for_rate_limit(requests_per_minute: int):
    global _last_call
    interval = 60.0 / max(1, requests_per_minute)
    with _rate_lock:
        wait = _last_call + interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _content_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):  # một số provider trả danh sách các phần
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return content if isinstance(content, str) else str(content)


_usage = ContextVar("llm_usage", default=None)


@contextmanager
def capture_usage():
    """Collect only calls made in this row, including parallel map calls."""
    calls = []
    token = _usage.set(calls)
    try:
        yield calls
    finally:
        _usage.reset(token)


def _record_usage(response):
    calls = _usage.get()
    if calls is None:
        return
    metadata = getattr(response, "response_metadata", None) or {}
    usage = (getattr(response, "usage_metadata", None) or metadata.get("token_usage")
             or metadata.get("usage") or metadata.get("usage_metadata"))
    if not isinstance(usage, dict):
        return
    counts = {}
    for field, aliases in {
        "input_tokens": ("input_tokens", "prompt_tokens", "prompt_token_count"),
        "output_tokens": ("output_tokens", "completion_tokens", "candidates_token_count"),
        "total_tokens": ("total_tokens", "total_token_count"),
    }.items():
        for alias in aliases:
            if isinstance(usage.get(alias), int):
                counts[field] = usage[alias]
                break
    if counts:
        if "input_tokens" in counts and "output_tokens" in counts:
            counts.setdefault("total_tokens", counts["input_tokens"] + counts["output_tokens"])
        calls.append(counts)


def call_llm(llm, prompt: str, retries: int | None = None, backoff: float = 2.0, throttle: bool = False) -> str:
    """Gọi LLM và trả về text. Lỗi (VD 429 vượt giới hạn) thì chờ backoff × 2^lần_thử rồi thử lại.

    throttle=True giãn đều các lượt gọi theo LLM_REQUESTS_PER_MINUTE — dùng cho việc chạy hàng loạt
    (trích xuất đồ thị, tóm tắt cụm, map của global search). Câu hỏi đơn lẻ để mặc định False.
    """
    retries = config.LLM_MAX_RETRIES if retries is None else retries
    for attempt in range(retries + 1):
        if throttle:
            _wait_for_rate_limit(config.LLM_REQUESTS_PER_MINUTE)
        try:
            response = llm.invoke(prompt)
            _record_usage(response)
            return _content_text(response)
        except Exception:
            if attempt == retries:
                raise
            time.sleep(backoff * 2 ** attempt)


def parse_json(text) -> dict | None:
    """Lấy object JSON đầu tiên trong output LLM (bỏ qua ```json fence và chữ thừa). Không có thì trả None."""
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for candidate in _FENCE.findall(text) + [text]:
        for match in re.finditer(r"\{", candidate):
            try:
                obj, _ = decoder.raw_decode(candidate, match.start())
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None
