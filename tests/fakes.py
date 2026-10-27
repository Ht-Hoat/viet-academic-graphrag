"""Đồ giả dùng trong test: LLM giả trả lời theo từ khoá trong prompt, không gọi mạng."""
from types import SimpleNamespace


class FakeLLM:
    """responses: {đoạn chữ có trong prompt: câu trả lời (chuỗi hoặc hàm nhận prompt)}. Ghi lại mọi prompt đã nhận."""

    model_name = "fake-llm"

    def __init__(self, responses=None, default="", fail_times=0):
        self.responses = responses or {}
        self.default = default
        self.fail_times = fail_times
        self.calls = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        if len(self.calls) <= self.fail_times:
            raise RuntimeError("429 Too Many Requests")
        for key, reply in self.responses.items():
            if key in prompt:
                return SimpleNamespace(content=reply(prompt) if callable(reply) else reply)
        return SimpleNamespace(content=self.default)
