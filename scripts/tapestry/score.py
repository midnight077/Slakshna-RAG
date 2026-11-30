"""Score saved runs: where did the correct passage end up?

    python3 scripts/tapestry/score.py --answers datasets/tapestry/legal_rag_bench/answers.jsonl \
        results/tapestry/legal_rag_bench/search_only.jsonl \
        results/tapestry/legal_rag_bench/search_rerank.jsonl

For each run file (from ask_questions.py) prints one row:
    Hit@1, Hit@5, Hit@10   share of questions whose correct passage is first / in the top 5 / top 10
    Hit@20                 ... in the top 20 ("-" if the run returned at most 10 passages per question)
    MRR@10                 average of 1/rank (1 if first, 1/2 if second, ... 0 if not in the top 10)
    seconds                median time per question; rerank = median reranking time
With exactly two runs it also counts the questions where the second run put
the correct passage higher, lower or at the same place as the first.
A question that failed or is missing counts as "not found". Standard library only.
"""

import argparse
import json
import os
import statistics

CUTOFF = 20  # deepest rank looked at (for Hit@20)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_rank(passage_ids, gold, cutoff=CUTOFF):
    """1-based position of `gold` in the first `cutoff` ids, or None if it is not there."""
    for position, pid in enumerate(passage_ids[:cutoff], start=1):
        if pid == gold:
            return position
    return None


def ranks(run_rows, answers):
    """{qid: rank or None} for every question in `answers`."""
    by_qid = {row["qid"]: row for row in run_rows}
    return {qid: gold_rank(by_qid.get(qid, {}).get("passage_ids", []), gold)
            for qid, gold in answers.items()}


def metrics(rank_by_qid):
    values = list(rank_by_qid.values())
    n = len(values)
    hit = lambda k: sum(1 for r in values if r is not None and r <= k) / n
    return {
        "questions": n,
        "hit@1": hit(1),
        "hit@5": hit(5),
        "hit@10": hit(10),
        "hit@20": hit(20),
        "mrr@10": sum(1 / r for r in values if r is not None and r <= 10) / n,
    }


def median_or_none(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def compare(first, second):
    """Questions where `second` ranks the correct passage higher / lower / the same as `first`."""
    def score(r):
        return 0 if r is None or r > 10 else 1 / r
    better = sum(1 for q in first if score(second[q]) > score(first[q]))
    worse = sum(1 for q in first if score(second[q]) < score(first[q]))
    return better, worse, len(first) - better - worse


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--answers", required=True)
    p.add_argument("runs", nargs="+", help="files written by ask_questions.py")
    args = p.parse_args()

    answers = {row["qid"]: row["passage_id"] for row in read_jsonl(args.answers)}
    print("| Run | Questions | Failed | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR@10 | Seconds per question | Rerank seconds |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    all_ranks = []
    for path in args.runs:
        rows = read_jsonl(path)
        rank_by_qid = ranks(rows, answers)
        all_ranks.append(rank_by_qid)
        m = metrics(rank_by_qid)
        asked = {row["qid"] for row in rows}
        failed = sum(1 for row in rows if "error" in row) + sum(1 for q in answers if q not in asked)
        seconds = median_or_none([row.get("seconds") for row in rows])
        rerank_ms = median_or_none([(row.get("timings_ms") or {}).get("rerank") for row in rows])
        name = os.path.splitext(os.path.basename(path))[0]
        # Hit@20 only means something if the run returned more than 10 passages.
        deep = any(len(row.get("passage_ids", [])) > 10 for row in rows)
        hit20 = f"{m['hit@20']:.2f}" if deep else "-"
        print(f"| {name} | {m['questions']} | {failed} | {m['hit@1']:.2f} | {m['hit@5']:.2f} | "
              f"{m['hit@10']:.2f} | {hit20} | {m['mrr@10']:.3f} | "
              f"{'-' if seconds is None else f'{seconds:.2f}'} | "
              f"{'-' if not rerank_ms else f'{rerank_ms / 1000:.2f}'} |")
    if len(all_ranks) == 2:
        better, worse, same = compare(*all_ranks)
        print(f"\nCompared with the first run, the second put the correct passage higher for "
              f"{better} questions, lower for {worse}, and at the same place for {same}.")


if __name__ == "__main__":
    main()
