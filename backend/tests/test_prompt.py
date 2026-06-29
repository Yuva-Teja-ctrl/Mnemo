from app.generation.prompt import build_messages, format_context
from app.retrieval.types import RetrievedChunk


def _chunk(cid: int, title: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=cid,
        document_title=title,
        chunk_index=0,
        content=content,
        score=0.9,
        source="vector",
    )


def test_format_context_numbers_chunks_with_titles():
    chunks = [_chunk(1, "Diet", "Creatine info."), _chunk(2, "Training", "Overload.")]
    ctx = format_context(chunks)
    assert "[1] (source: Diet)" in ctx
    assert "[2] (source: Training)" in ctx


def test_build_messages_includes_system_grounding_rules():
    msgs = build_messages("How does creatine work?", [_chunk(1, "Diet", "info")])
    assert msgs[0].role == "system"
    assert "ONLY" in msgs[0].content
    assert msgs[1].role == "user"
    assert "creatine" in msgs[1].content.lower()


def test_build_messages_handles_no_context():
    msgs = build_messages("unanswerable question", [])
    assert "couldn't find" in msgs[1].content.lower()
