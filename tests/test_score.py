import os
import sys
import tempfile
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from score import evaluate, load_run, ndcg_at_k


def test_ndcg_ranking():
    score = ndcg_at_k(["B", "A", "C"], {"A", "C"}, k=3)
    assert round(score, 4) == 0.6934


def test_perfect_ranking():
    assert ndcg_at_k(["A", "C", "B"], {"A", "C"}) == 1.0


def test_no_relevant_document_returned():
    assert ndcg_at_k(["B", "D"], {"A", "C"}) == 0.0


def test_topic_missing_from_run():
    scores, mean = evaluate({"topic-1": [("A", 1.0)]}, {"topic-1": {"A"}, "topic-2": {"B"}})
    assert scores["topic-2"] == 0.0
    assert mean == 0.5


def test_score_column_controls_ranking():
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as file:
        file.write("topic-1 Q0 A 1 1.0 test\n")
        file.write("topic-1 Q0 B 2 3.0 test\n")
        run_path = file.name

    try:
        run = load_run(run_path)
    finally:
        os.unlink(run_path)

    scores, _ = evaluate(run, {"topic-1": {"B"}}, k=1)
    assert scores["topic-1"] == 1.0


test_ndcg_ranking()
test_perfect_ranking()
test_no_relevant_document_returned()
test_topic_missing_from_run()
test_score_column_controls_ranking()
print("all tests passed")
