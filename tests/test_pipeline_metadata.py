from types import SimpleNamespace

from src.evaluation.runner import prompt_hash, run_questions
from src.pipelines import base, graph_rag
from tests.fakes import FakeLLM

QUESTION = {"id": "q", "question": "PhoBERT?", "type": "local", "ground_truth": "",
            "sources": [], "evidence": []}


def test_prompt_hash(monkeypatch):
    before = prompt_hash()
    monkeypatch.setattr(graph_rag, "ANALYZE_PROMPT", "changed")
    after = prompt_hash()
    assert after != before
    monkeypatch.setattr(base, "ANSWER_PROMPT", "changed")
    assert prompt_hash() != after


def test_usage_and_fallback(sample_env):
    class Model:
        def invoke(self, prompt):
            if prompt.startswith(graph_rag.ANALYZE_PROMPT.split("{question}")[0]):
                return SimpleNamespace(content="bad", usage_metadata={"input_tokens": 4, "output_tokens": 1})
            return SimpleNamespace(content="bad", response_metadata={"token_usage": {"prompt_tokens": 3,
                                                                                   "completion_tokens": 2}})

    rag = graph_rag.GraphRAG(sample_env.store, Model(), vectorstore=sample_env.vectorstore)
    other = graph_rag.GraphRAG(sample_env.store, FakeLLM(default='{"type":"LOCAL","entities":[]}'),
                               vectorstore=sample_env.vectorstore)
    first, second = run_questions({"a": rag, "b": other}, [QUESTION], progress=False)
    assert first["prompt_hash"] == second["prompt_hash"] == prompt_hash()
    assert first["analysis_fallback"] is True and second["analysis_fallback"] is False
    assert first["token_usage"] == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    assert "token_usage" not in second


def test_parallel_usage(sample_env):
    class Model:
        def invoke(self, prompt):
            return SimpleNamespace(content='{"type":"GLOBAL","entities":[],"answer":"ok","score":90}',
                                   usage_metadata={"total_tokens": 3})

    rag = graph_rag.GraphRAG(sample_env.store, Model(), vectorstore=sample_env.vectorstore,
                             communities=sample_env.communities)
    row, = run_questions({"graph": rag}, [QUESTION], progress=False)
    assert row["search_type"] == "Global" and not row["analysis_fallback"]
    assert row["token_usage"] == {"total_tokens": 3 * (2 + len(row["communities"]))}
