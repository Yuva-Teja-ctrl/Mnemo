from app.ingestion.chunker import chunk_text


def test_empty_input_produces_no_chunks():
    assert chunk_text("", 100, 10) == []
    assert chunk_text("   \n\n  ", 100, 10) == []


def test_short_text_is_single_chunk():
    chunks = chunk_text("A short note.", 100, 10)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].text == "A short note."


def test_chunks_respect_size_budget():
    text = ("Sentence about machine learning. " * 50).strip()
    size, overlap = 200, 40
    chunks = chunk_text(text, size, overlap)
    assert len(chunks) > 1
    # Each chunk stays within size + overlap (overlap is prepended from prev chunk).
    assert all(len(c.text) <= size + overlap for c in chunks)


def test_indices_are_sequential():
    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three.\n\n" * 10
    chunks = chunk_text(text, 120, 20)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_overlap_carries_context_between_chunks():
    text = "alpha. " * 100
    chunks = chunk_text(text, 100, 30)
    # With overlap, the start of a later chunk should echo the tail of the previous.
    assert len(chunks) >= 2
    prev_tail = chunks[0].text[-10:]
    assert prev_tail.split()[-1] in chunks[1].text
