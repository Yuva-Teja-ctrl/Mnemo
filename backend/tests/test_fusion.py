from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.types import RetrievedChunk


def _chunk(cid: int, source: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=1,
        document_title="Doc",
        chunk_index=cid,
        content=f"chunk {cid}",
        score=0.0,
        source=source,
    )


def test_item_in_both_lists_ranks_first():
    vector = [_chunk(1, "vector"), _chunk(2, "vector"), _chunk(3, "vector")]
    keyword = [_chunk(2, "keyword"), _chunk(4, "keyword"), _chunk(1, "keyword")]
    fused = reciprocal_rank_fusion([vector, keyword])
    # Chunk 2 is near the top of both lists -> should win.
    assert fused[0].chunk_id == 2


def test_fusion_deduplicates_union():
    a = [_chunk(1, "vector"), _chunk(2, "vector")]
    b = [_chunk(2, "keyword"), _chunk(3, "keyword")]
    fused = reciprocal_rank_fusion([a, b])
    assert {c.chunk_id for c in fused} == {1, 2, 3}


def test_fusion_merges_source_labels():
    a = [_chunk(1, "vector")]
    b = [_chunk(1, "keyword")]
    fused = reciprocal_rank_fusion([a, b])
    assert fused[0].source == "keyword+vector"


def test_empty_lists_return_empty():
    assert reciprocal_rank_fusion([[], []]) == []
