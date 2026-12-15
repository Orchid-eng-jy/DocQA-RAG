"""反馈只留最小元数据，不记录问题、原文、答案、密钥或文件名。"""
import json
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parents[1] / "results/feedback.jsonl"


def record_feedback(query_id, mode, size, overlap, hits, retrieval_ms, total_ms, useful,
                    path=LOG_PATH):
    row = dict(query_id=query_id, mode=mode, chunk_size=size, overlap=overlap,
               top_k=4, evidence_ids=[h.chunk.chunk_id for h in hits],
               retrieval_ms=round(retrieval_ms, 2), total_ms=round(total_ms, 2), useful=useful)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
