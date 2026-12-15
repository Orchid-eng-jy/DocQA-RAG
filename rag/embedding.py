"""只在进程中缓存公开模型。每个知识库的向量矩阵由其 Index 持有。"""
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[1] / ".cache" / "bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


@lru_cache(maxsize=1)
def load_model():
    if not (MODEL_PATH / "model.safetensors").is_file():
        raise FileNotFoundError("请先运行 python scripts/download_model.py 下载 BGE")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(4, torch.get_num_threads()))
    return SentenceTransformer(str(MODEL_PATH), device="cpu", local_files_only=True)


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def encode(texts: list[str], *, query=False) -> np.ndarray:
    model = load_model()
    # 800 字符的中文块可能超过 BGE 的 512 token 上限。分段编码后按块取均值，
    # 再做 L2 归一化，保留原块的证据边界，避免直接截掉尾部。
    pieces, starts = [], []
    for text in texts:
        starts.append(len(pieces))
        if query:
            text = QUERY_PREFIX + text
        offsets = model.tokenizer(text, add_special_tokens=False, truncation=False,
                                  return_offsets_mapping=True, verbose=False)["offset_mapping"]
        limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add()
        cuts = [0] + [offsets[i][0] for i in range(limit, len(offsets), limit)] + [len(text)]
        pieces.extend(text[a:b] for a, b in zip(cuts, cuts[1:]))
    vectors = model.encode(pieces, batch_size=16, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
    starts.append(len(pieces))
    return normalize(np.stack([vectors[i:j].mean(axis=0) for i, j in zip(starts, starts[1:])]))
