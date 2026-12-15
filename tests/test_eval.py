import pytest

from eval.dataset import load_dataset
from eval.run_eval import evaluate_one, evidence_rank, summarize
from rag.ingest import chunk_sections, parse_document
from rag.retrieval import Hit, Index


def test_evidence_boundaries():
    sections = parse_document("a.txt", b"abcdefghij\n\nabcdefghij")
    chunks = chunk_sections(sections, 6, 2)
    evidence = [dict(filename="a.txt", page=None, paragraph=1, start=4, end=8)]
    assert evidence_rank([Hit(chunks[0], 1)], evidence) == (0, 0)
    assert evidence_rank([Hit(chunks[-1], 1)], evidence) == (0, 0)
    hits = [Hit(chunks[0], 1), Hit(chunks[1], 0.2)]
    assert evidence_rank(hits, evidence) == (2, 1)
    assert evidence_rank([Hit(chunk_sections(sections, 10, 0)[0], 1)], evidence) == (1, 1)


def test_exclude_unanswerable_and_partial():
    base = dict(answerable=True, first_rank=0, evidence_count=1, covered=0, retrieval_ms=2,
                answer=None, error=None)
    rows = [base, dict(base, first_rank=2, evidence_count=2, covered=1),
            dict(base, answerable=False, evidence_count=0)]
    summary = summarize(rows)
    assert (summary["n_answerable"], summary["n_unanswerable"]) == (2, 1)
    assert summary["hit_at_4"] == .5
    assert summary["mrr_at_4"] == .25
    assert summary["multi_full_at_4"] == 0
    assert summary["n_generated"] == 0 and summary["latency_p50_ms"] is None
    assert summary["answer_accuracy"] is None


def test_dataset_and_offline():
    sections, dev = load_dataset("dev")
    _, test = load_dataset("test")
    assert len(dev) == 8 and len(test) == 30
    assert not {q["id"] for q in dev} & {q["id"] for q in test}
    assert sum(q["answerable"] for q in test) == 25
    idx = Index(chunk_sections(sections), use_vectors=False)
    assert evaluate_one(idx, dev[0], "bm25", None)["first_rank"] == 1
    with pytest.raises(ValueError):
        load_dataset("all")


def test_manual_scores_require_complete_reviews():
    from eval.score import manual_scores
    questions = [dict(id="1", question="a", reference="b", answerable=True),
                 dict(id="2", question="c", reference=None, answerable=False)]
    row = dict(id="1", question="a", reference="b", grade="部分正确",
               reason="只回答了第一问", cited_facts="2", supported_facts="1")
    rows = [row, dict(row, id="2", question="c", reference="", grade="正确拒答",
                      reason="明确拒答", cited_facts="0", supported_facts="0")]
    scores = manual_scores(rows, questions)
    assert scores["answer_accuracy"] == 0 and scores["abstention_accuracy"] == 1
    assert scores["citation_support_rate"] == .5
    with pytest.raises(ValueError):
        manual_scores(rows[:1], questions)
    with pytest.raises(ValueError):
        manual_scores([row, dict(rows[1], reason="")], questions)
