"""在 review.csv 的副本上完成人工核验后运行，不覆盖原始实验。"""
import argparse
import csv
from pathlib import Path

from eval.dataset import load_dataset
from eval.run_eval import write_csv


def manual_scores(rows, questions):
    by_id = {q["id"]: q for q in questions}
    if len(rows) != len(by_id) or {r["id"] for r in rows} != set(by_id):
        raise ValueError("每组应恰好覆盖分组内全部题目各一次")
    correct = refused = supported = cited = 0
    for r in rows:
        q = by_id[r["id"]]
        allowed = ("正确", "部分正确", "错误") if q["answerable"] else ("正确拒答", "错误")
        if (r["grade"] not in allowed or not r["reason"].strip()
                or r["question"] != q["question"] or r["reference"] != (q["reference"] or "")):
            raise ValueError(f"{r['id']} 缺少评分依据、等级不合法或参考内容已改变")
        n, good = int(r["cited_facts"]), int(r["supported_facts"])
        if not 0 <= good <= n:
            raise ValueError(f"{r['id']} 引用事实数不合法")
        correct += r["grade"] == "正确"
        refused += r["grade"] == "正确拒答"
        cited += n
        supported += good
    n_answerable = sum(q["answerable"] for q in questions)
    n_unknown = len(rows) - n_answerable
    return dict(answer_accuracy=correct / n_answerable, n_answerable=n_answerable,
                citation_support_rate=supported / cited if cited else None, cited_facts=cited,
                abstention_accuracy=refused / n_unknown if n_unknown else None, n_unanswerable=n_unknown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    args = parser.parse_args()
    _, questions = load_dataset(args.split)
    groups = {}
    with args.review.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            groups.setdefault(row["config"], []).append(row)
    if not groups:
        parser.error("没有待统计的评分")
    status = "verified" if all(q["status"] == "verified" for q in questions) else "provisional"
    try:
        scores = [dict(config=key, status=status, split=args.split) | manual_scores(rows, questions)
                  for key, rows in groups.items()]
    except ValueError as exc:
        parser.error(str(exc))
    write_csv(args.review.with_suffix(".scores.csv"), scores)


if __name__ == "__main__":
    main()
