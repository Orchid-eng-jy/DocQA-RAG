import json
from unittest.mock import patch

import httpx
from openai import APIConnectionError, APITimeoutError
import pytest

from rag.feedback import record_feedback
from rag.generation import REFUSAL, GenerationError, Settings, generate, validate_answer
from rag.ingest import chunk_sections, parse_document
from rag.retrieval import Hit

CFG = Settings("http://localhost:11434/v1", "test", "fake-unit-key")
HITS = [Hit(chunk_sections(parse_document("private.txt", b"private text"))[0], 1.0)]


@pytest.mark.parametrize("bad", ["答案", "答案[0]", "[1]", "答案[2]", "答案[1][9]",
                                  "答案[1,2]", "答案[1][x]", "答案【1】", "答案[-1]"])
def test_bad_citations(bad):
    assert not validate_answer(bad, 1).valid


def test_citations():
    result = validate_answer("甲[2]，乙[1][2]。", 2)
    assert result.valid and result.citations == (2, 1) and not result.refused
    assert validate_answer(REFUSAL, 0).refused


def test_no_evidence():
    with patch("rag.generation.OpenAI") as factory:
        assert generate("哪里？", [], CFG).refused
        with pytest.raises(GenerationError):
            generate(" ", HITS, CFG)
        factory.assert_not_called()


@pytest.mark.parametrize("error,msg", [(APITimeoutError, "超时"), (APIConnectionError, "请求失败")])
def test_error(error, msg):
    with patch("rag.generation.OpenAI") as factory:
        create = factory.return_value.__enter__.return_value.chat.completions.create
        create.side_effect = error(request=httpx.Request("POST", "https://example.org"))
        with pytest.raises(GenerationError, match=msg) as exc:
            generate("question", HITS, CFG)
        assert "fake-unit-key" not in str(exc.value)
        assert factory.call_args.kwargs["max_retries"] == 1
        assert factory.call_args.kwargs["timeout"] == 45


def test_empty_response():
    with patch("rag.generation.OpenAI") as factory:
        create = factory.return_value.__enter__.return_value.chat.completions.create
        create.return_value.choices = []
        with pytest.raises(GenerationError, match="格式"):
            generate("question", HITS, CFG)


def test_env(monkeypatch):
    monkeypatch.delenv("DOCQA_API_KEY", raising=False)
    with pytest.raises(GenerationError):
        Settings.from_env()
    assert CFG.local and "fake-unit-key" not in repr(CFG)
    assert not Settings("https://localhost.example.org", "test", "x").local


def test_feedback(tmp_path):
    path = tmp_path / "feedback.jsonl"
    record_feedback("qid", "rrf", 500, 80, HITS, 8, 11, False, path)
    assert "private" not in path.read_text()
    row = json.loads(path.read_text())
    assert row["evidence_ids"] == [HITS[0].chunk.chunk_id] and row["useful"] is False
