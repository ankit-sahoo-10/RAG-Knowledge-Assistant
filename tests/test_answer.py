import json
from types import SimpleNamespace

from app.answer import GeminiAnswerer, build_prompt
from app.documents import Document, chunk_corpus
from app.embeddings import HashEmbedder
from app.knowledge_base import KnowledgeBase
from app.retrieval import Hit

DOCS = [Document("doc-1", "Runbook: ledger-sync", "# Runbook: ledger-sync\n\nledger-sync listens on port 8080.\n")]


class FakeModels:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate_content(self, model, contents, config):
        self.prompts.append(contents)
        return SimpleNamespace(text=json.dumps(self.reply))


def setup(tmp_path, reply):
    kb = KnowledgeBase(tmp_path).build(chunk_corpus(DOCS), HashEmbedder())
    models = FakeModels(reply)
    return kb, models, GeminiAnswerer(SimpleNamespace(models=models), "m")


def test_prompt_numbers_sources():
    kb = KnowledgeBase("unused")
    kb.chunks = {c.id: c for c in chunk_corpus(DOCS)}
    prompt = build_prompt("port?", [Hit("doc-1#0", "doc-1", 1.0, {})], kb)
    assert "[1] (doc doc-1)\nRunbook: ledger-sync" in prompt
    assert prompt.endswith("Question: port?")


def test_answer_parses_model_json(tmp_path):
    kb, models, answerer = setup(tmp_path, {"answer": "Port 8080 [1].", "answerable": True, "citations": [1]})
    ans = answerer.answer("port?", [Hit("doc-1#0", "doc-1", 1.0, {})], kb)
    assert (ans.text, ans.answerable, ans.citations) == ("Port 8080 [1].", True, [1])
    assert len(models.prompts) == 1


def test_no_hits_skips_the_model(tmp_path):
    kb, models, answerer = setup(tmp_path, {})
    assert answerer.answer("anything", [], kb).answerable is False
    assert models.prompts == []


def test_transient_errors_are_retried(tmp_path):
    from google.genai import errors

    kb, models, _ = setup(tmp_path, {"answer": "Port 8080 [1].", "answerable": True, "citations": [1]})
    calls = []

    def flaky(**kw):
        calls.append(1)
        if len(calls) < 3:
            raise errors.APIError(503, {"error": {"message": "high demand", "status": "UNAVAILABLE"}})
        return models.generate_content(**kw)

    answerer = GeminiAnswerer(SimpleNamespace(models=SimpleNamespace(generate_content=flaky)), "m",
                              sleep=lambda s: None)
    assert answerer.answer("port?", [Hit("doc-1#0", "doc-1", 1.0, {})], kb).answerable
    assert len(calls) == 3


def test_other_errors_are_not_retried(tmp_path):
    import pytest
    from google.genai import errors

    kb, _, _ = setup(tmp_path, {})
    calls = []

    def bad(**kw):
        calls.append(1)
        raise errors.APIError(400, {"error": {"message": "bad request", "status": "INVALID_ARGUMENT"}})

    answerer = GeminiAnswerer(SimpleNamespace(models=SimpleNamespace(generate_content=bad)), "m",
                              sleep=lambda s: None)
    with pytest.raises(errors.APIError):
        answerer.answer("port?", [Hit("doc-1#0", "doc-1", 1.0, {})], kb)
    assert len(calls) == 1
