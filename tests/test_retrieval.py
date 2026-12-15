import numpy as np
import pytest

from rag import retrieval
from rag.embedding import normalize
from rag.ingest import chunk_sections, parse_document
from rag.retrieval import Index, ordered, rrf, tokenize


def tiny():
    return chunk_sections(parse_document("demo.txt", "数据导出 CSV\n\n温度统计\n\n降雨".encode()))


def test_rrf_formula_and_tie_break():
    scores = rrf([["z", "a", "b"], ["a", "z", "c"]])
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 63)
    assert ordered(scores, 4) == ["a", "z", "b", "c"]
    assert ordered(rrf([["a", "z", "c"], ["z", "a", "b"]]), 4) == ["a", "z", "b", "c"]
    assert rrf([[], []]) == {}


def test_cosine():
    x = normalize(np.array([[3., 4.], [0., 0.]]))
    np.testing.assert_allclose(x, [[.6, .8], [0., 0.]])


def test_bm25():
    idx = Index(tiny(), use_vectors=False)
    assert idx.search("  csv ", "bm25")[0].chunk.paragraph == 1
    assert idx.search("unmatchedxyz", "bm25") == []
    assert "temp_c" in tokenize("TEMP_C 温度!")
    assert Index(tiny()[:1], use_vectors=False).search("导出", "bm25")
    assert Index([]).search("测试") == []
    assert idx.search("  ") == []
    with pytest.raises(ValueError):
        idx.search("测试", "vector")
    with pytest.raises(ValueError):
        idx.search("测试", "x")


def test_three_modes_and_cache(monkeypatch):
    calls = []

    def fake_encode(texts, query=False):
        calls.append(query)
        if query:
            return np.array([[1., 0.]])
        return np.array([[0., 1.], [1., 0.], [-1., 0.]])

    monkeypatch.setattr(retrieval, "encode", fake_encode)
    idx = Index(tiny())
    assert idx.search("csv", "vector")[0].chunk.paragraph == 2
    assert idx.search("csv", "bm25")[0].chunk.paragraph == 1
    assert idx.search("csv", "rrf", 1)[0].chunk.paragraph == 1
    assert calls == [False, True, True]
