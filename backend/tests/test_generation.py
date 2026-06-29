import pytest

import app.generation.service as svc
from app.generation.llm import MissingAPIKeyError
from app.retrieval.types import RetrievedChunk


def _chunks():
    return [
        RetrievedChunk(1, 10, "Diet", 0, "Creatine: 5 grams daily.", 0.9, "vector"),
        RetrievedChunk(2, 11, "Sleep", 1, "Deep sleep aids recovery.", 0.7, "keyword"),
    ]


class FakeClient:
    def __init__(self, tokens):
        self._tokens = tokens

    async def stream_chat(self, messages):
        for t in self._tokens:
            yield t


@pytest.fixture(autouse=True)
def patch_retrieve(monkeypatch):
    async def fake_retrieve(session, q, top_k=None):
        return _chunks()

    monkeypatch.setattr(svc, "retrieve", fake_retrieve)


async def _collect(question, client):
    return [ev async for ev in svc.answer_question(None, question, client=client)]


async def test_event_order_sources_then_tokens_then_done():
    client = FakeClient(["Creatine ", "is dosed at 5 grams ", "daily [1]."])
    events = await _collect("creatine dose?", client)
    types = [e["type"] for e in events]
    assert types[0] == "sources"
    assert types[-1] == "done"
    assert "token" in types


async def test_sources_are_numbered_and_complete():
    events = await _collect("q", FakeClient(["ok"]))
    sources = events[0]["sources"]
    assert [s["marker"] for s in sources] == [1, 2]
    assert sources[0]["document_title"] == "Diet"


async def test_answer_preserves_citations():
    events = await _collect("q", FakeClient(["See [1] and [2]."]))
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    assert "[1]" in answer and "[2]" in answer


async def test_missing_api_key_surfaces_error_event():
    class BadClient:
        async def stream_chat(self, messages):
            raise MissingAPIKeyError("no key configured")
            yield  # pragma: no cover

    events = await _collect("q", BadClient())
    assert any(e["type"] == "error" for e in events)
    assert not any(e["type"] == "done" for e in events)
