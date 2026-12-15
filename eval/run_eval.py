"""python -m eval.run_eval --split dev。显式加 --generate 才会调用模型。"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from eval.dataset import load_dataset
from rag.generation import GenerationError, MAX_TOKENS, Settings, generate
from rag.ingest import chunk_sections
from rag.retrieval import Index


def evidence_rank(hits, evidence):
    """每条证据须被单个块完整包含。不同配置都比较原始页/段的半开区间。"""
    ranks = []
    for e in evidence:
        for rank, hit in enumerate(hits, 1):
            c = hit.chunk
            if ((c.filename, c.page, c.paragraph) == (e["filename"], e["page"], e["paragraph"])
                    and c.char_start <= e["start"] and c.char_end >= e["end"]):
                ranks.append(rank)
                break
    return min(ranks, default=0), len(ranks)


def evaluate_one(index, q, mode, settings):
    start = perf_counter()
    hits = index.search(q["question"], mode)
    retrieval_ms = (perf_counter() - start) * 1000
    answer = error = None
    if settings and hits:
        try:
            answer = generate(q["question"], hits, settings)
        except GenerationError as exc:
            error = str(exc)
    total_ms = (perf_counter() - start) * 1000
    rank, covered = evidence_rank(hits, q["evidence"])
    return dict(id=q["id"], question=q["question"], answerable=q["answerable"],
                evidence_count=len(q["evidence"]), first_rank=rank, covered=covered,
                hits=[dict(chunk_id=h.chunk.chunk_id, filename=h.chunk.filename,
                           score=h.score) for h in hits],
                retrieval_ms=round(retrieval_ms, 4), total_ms=round(total_ms, 4) if answer else None,
                answer=answer.text if answer else None, citations=answer.citations if answer else [],
                format_valid=answer.valid if answer else None,
                exact_refusal=answer.refused if answer else None, error=error)


def percentile(rows, key, p):
    return round(float(np.percentile([r[key] for r in rows], p)), 3) if rows else None


def summarize(rows):
    labeled = [r for r in rows if r["answerable"]]
    multi = [r for r in labeled if r["evidence_count"] > 1]
    generated = [r for r in rows if r["answer"] is not None]
    return dict(
        n_answerable=len(labeled), n_unanswerable=len(rows) - len(labeled),
        hit_at_4=round(sum(r["first_rank"] > 0 for r in labeled) / len(labeled), 5),
        mrr_at_4=round(sum(1/r["first_rank"] for r in labeled if r["first_rank"]) / len(labeled), 5),
        n_multi=len(multi), multi_full_at_4=(
            sum(r["covered"] == r["evidence_count"] for r in multi) / len(multi) if multi else None),
        n_retrieval=len(rows), retrieval_p50_ms=percentile(rows, "retrieval_ms", 50),
        retrieval_p95_ms=percentile(rows, "retrieval_ms", 95),
        n_generated=len(generated), n_errors=sum(bool(r["error"]) for r in rows),
        latency_p50_ms=percentile(generated, "total_ms", 50),
        latency_p95_ms=percentile(generated, "total_ms", 95),
        n_invalid_format=sum(not r["format_valid"] for r in generated) if generated else None,
        n_exact_refusal_unanswerable=sum(r["exact_refusal"] for r in generated
                                        if not r["answerable"]) if generated else None,
        answer_accuracy=None, citation_support_rate=None, abstention_accuracy=None,
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(split, output, settings=None, bm25_only=False):
    sections, questions = load_dataset(split)
    status = "verified" if all(q["status"] == "verified" for q in questions) else "provisional"
    output.mkdir(exist_ok=True, parents=True)
    if any((output / name).exists() for name in ("metrics.csv", "predictions.jsonl", "review.csv")):
        raise ValueError("输出已存在，请用 --out 指定新的目录，避免覆盖历史实验或评分。")
    summaries, reviews = [], []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as log:
        for size, overlap in [(500, 80), (800, 100)]:
            index = Index(chunk_sections(sections, size, overlap), use_vectors=not bm25_only)
            for mode in (["bm25"] if bm25_only else ["vector", "bm25", "rrf"]):
                config = f"{mode}_{size}_{overlap}"
                meta = dict(status=status, split=split, config=config, chunk_size=size,
                            overlap=overlap, top_k=4, n_chunks=len(index.chunks),
                            model=settings.model if settings else "", temperature=0 if settings else "",
                            max_tokens=MAX_TOKENS if settings else "")
                rows = []
                for q in questions:
                    r = evaluate_one(index, q, mode, settings)
                    rows.append(r)
                    log.write(json.dumps(meta | r, ensure_ascii=False) + "\n")
                    if settings:
                        # 仅为公开样例生成复核表。带编号的证据取自当次检索，不让模型自评。
                        cited = "\n".join(f"[{i}] {index.chunks[h['chunk_id']].text}"
                                          for i, h in enumerate(r["hits"], 1) if i in r["citations"])
                        reviews.append(dict(config=config, id=q["id"], status=status,
                                            question=q["question"], reference=q["reference"],
                                            answer=r["answer"], cited_text=cited, error=r["error"],
                                            grade="", cited_facts="", supported_facts="", reason=""))
                summary = meta | summarize(rows)
                summaries.append(summary)
                print(config, "Hit@4", summary["hit_at_4"], "MRR@4", summary["mrr_at_4"],
                      "generated", summary["n_generated"], "errors", summary["n_errors"], flush=True)
    write_csv(output / "metrics.csv", summaries)
    if reviews:
        write_csv(output / "review.csv", reviews)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--generate", action="store_true", help="对所选分组每个配置都调用真实模型")
    parser.add_argument("--bm25-only", action="store_true", help="无 BGE 权重时单跑 BM25")
    parser.add_argument("--allow-remote", action="store_true",
                        help="同意将公开示例问题与最多 4 个片段发送给配置的外部模型")
    args = parser.parse_args()
    try:
        settings = Settings.from_env() if args.generate else None
        if settings and not settings.local and not args.allow_remote:
            parser.error("外部模型会收到公开示例问题与最多 4 个原文片段。确认后加 --allow-remote。")
        run(args.split, args.out or Path("results/local") / args.split, settings, args.bm25_only)
    except (ValueError, GenerationError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
