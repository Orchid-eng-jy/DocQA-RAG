"""小语料精确检索。排序始终用 chunk_id 打破同分。"""
from dataclasses import dataclass
import logging
import re

import jieba
from rank_bm25 import BM25Plus

from rag.embedding import encode
from rag.ingest import Chunk

jieba.setLogLevel(logging.WARNING)
MODES = ("rrf", "vector", "bm25")
DEPTH = 10
TOP_K = 4


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    # 先保留 temp_c、SH-01 等完整标识符，再交给 jieba 处理中文。
    terms = []
    for part in re.findall(r"[a-z0-9]+(?:[_.-][a-z0-9]+)*(?:\+\+|#)?|[一-鿿]+", text.lower()):
        terms.extend([part] if part.isascii() else jieba.lcut(part))
    return terms


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


def ordered(scores: dict[str, float], limit: int) -> list[str]:
    return sorted(scores, key=lambda cid: (-scores[cid], cid))[:limit]


class Index:
    def __init__(self, chunks: list[Chunk], *, use_vectors=True):
        self.chunks = {c.chunk_id: c for c in chunks}
        texts = [c.text for c in self.chunks.values()]
        tokens = [tokenize(text) for text in texts]
        # delta=0 去掉未匹配项的常数分；此实现的正 IDF 也适用于单篇小语料。
        self.bm25 = BM25Plus(tokens, delta=0) if any(tokens) else None
        self.vectors = encode(texts) if texts and use_vectors else None

    def search(self, question: str, mode="rrf", top_k=TOP_K) -> list[Hit]:
        if mode not in MODES:
            raise ValueError("未知检索模式")
        question = question.strip()
        if not question or not self.chunks or top_k <= 0:
            return []
        scores = {}
        if mode in ("bm25", "rrf") and self.bm25:
            weights = self.bm25.get_scores(tokenize(question))
            scores = {cid: float(w) for cid, w in zip(self.chunks, weights) if w > 0}
        if mode in ("vector", "rrf"):
            if self.vectors is None:
                raise ValueError("当前索引仅支持 BM25，请下载 BGE 后重新建库")
            vector = encode([question], query=True)[0]
            dense = dict(zip(self.chunks, (self.vectors @ vector).tolist()))
            if mode == "rrf":
                scores = rrf([ordered(dense, DEPTH), ordered(scores, DEPTH)])
            else:
                scores = dense
        return [Hit(self.chunks[cid], scores[cid]) for cid in ordered(scores, top_k)]
