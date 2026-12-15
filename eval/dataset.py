"""评测只读取固定公开样例。开发题和测试题永不合并计分。"""
from hashlib import sha256
import json
from pathlib import Path

from rag.ingest import SAMPLE_DIR, sample_sections

HERE = Path(__file__).parent


def load_dataset(split: str):
    if split not in ("dev", "test"):
        raise ValueError("请选择 dev 或 test")
    actual = {p.name: sha256(p.read_bytes()).hexdigest() for p in SAMPLE_DIR.iterdir() if p.is_file()}
    if actual != json.loads((HERE / "manifest.json").read_text(encoding="utf-8")):
        raise ValueError("语料哈希或文件列表有变，请检查版本")
    sections = sample_sections()
    sources = {(s.filename, s.page, s.paragraph): s.text for s in sections}
    seen_ids, seen_questions = set(), set()
    selected = []
    for name, file in [("dev", "dev.jsonl"), ("test", "questions.jsonl")]:
        for line in (HERE / file).read_text(encoding="utf-8").splitlines():
            q = json.loads(line)
            if q["split"] != name or q["id"] in seen_ids or q["question"] in seen_questions:
                raise ValueError(f"分组有误或题目重复：{q['id']}")
            seen_ids.add(q["id"])
            seen_questions.add(q["question"])
            if q["answerable"] != bool(q["evidence"]) or q["answerable"] != bool(q["reference"]):
                raise ValueError(f"题型与证据或答案冲突：{q['id']}")
            for e in q["evidence"]:
                text = sources[e["filename"], e["page"], e["paragraph"]]
                if not (0 <= e["start"] < e["end"] <= len(text)
                        and text[e["start"]:e["end"]] == e["quote"]):
                    raise ValueError(f"证据与原文不符：{q['id']}")
            if split == name:
                selected.append(q)
    return sections, selected
