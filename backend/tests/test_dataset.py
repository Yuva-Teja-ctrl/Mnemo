"""Guards the eval dataset's integrity so the harness measures valid targets."""

import json
from pathlib import Path

from evals.metrics import is_relevant

DATASET = json.loads(
    (Path(__file__).resolve().parent.parent / "evals" / "dataset.json").read_text()
)


def test_every_answer_span_exists_in_corpus():
    corpus = "\n".join(d["content"] for d in DATASET["corpus"])
    for q in DATASET["questions"]:
        assert is_relevant(corpus, q["answer_span"]), (
            f"answer span not found in corpus: {q['answer_span']!r}"
        )


def test_questions_have_required_fields():
    valid_categories = {"semantic", "numeric", "keyword"}
    for q in DATASET["questions"]:
        assert q["question"] and q["answer_span"]
        assert q["category"] in valid_categories
