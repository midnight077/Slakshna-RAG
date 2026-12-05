"""Score saved runs: where did the correct passage end up?

    python3 scripts/tapestry/score.py --answers datasets/tapestry/legal_rag_bench/answers.jsonl \
        results/tapestry/legal_rag_bench/search_only.jsonl \
        results/tapestry/legal_rag_bench/search_rerank.jsonl

    python3 scripts/tapestry/score.py --answers datasets/tapestry/evidence_inference/answers.jsonl \
        --home-site iitd results/tapestry/evidence_inference/*.jsonl

--answers has one line per question: {"qid", "passage_id"} (one correct
passage) or {"qid", "passage_ids": [...]} (several; finding any one counts),
optionally with "article" (the document the passages come from; a passage id
is "<article>-<n>") and "site" (which node holds that article).

For each run file (from ask_questions.py) prints one row:
    Hit@1, Hit@5, Hit@10   share of questions with a correct passage first / in the top 5 / top 10
    Hit@20                 ... in the top 20 ("-" if the run returned at most 10 passages per question)
    MRR@10                 average of 1/rank of the first correct passage (0 if not in the top 10)
    Article Hit@10         a passage of the right article is in the top 10 ("-" without "article")
    seconds                median time per question; rerank = median reranking time
Then a second table of checks per run:
    Peer problems          questions where a peer failed, was flagged, or a returned passage was flagged
    Rerank failed          questions where the reranker failed and similarity order was kept
    From peers             share of the returned passages that came from a peer
    Peer seconds           median time spent on peers (choosing clusters, fetching, re-checking scores)
--questions FILE scores only the questions in FILE (the file the runs asked;
default: every question in --answers).
--home-site SITE repeats the first table for the questions whose article is on
SITE's node and for those whose article is on a peer.
With exactly two runs it also counts the questions where the second run put
a correct passage higher, lower or at the same place as the first.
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


def article_of(passage_id):
    """The article part of a passage id "<article>-<n>"."""
    return passage_id.rsplit("-", 1)[0]


def gold_rank(passage_ids, gold, cutoff=CUTOFF):
    """1-based position of the first id in `gold` (one id or a set of ids) among the
    first `cutoff` ids, or None if none is there."""
    gold = {gold} if isinstance(gold, str) else set(gold)
    for position, pid in enumerate(passage_ids[:cutoff], start=1):
        if pid in gold:
            return position
    return None


def ranks(run_rows, answers, key=None):
    """{qid: rank or None} for every question in `answers` ({qid: gold id or ids}).
    `key` maps each returned id first (e.g. article_of)."""
    by_qid = {row["qid"]: row for row in run_rows}
    result = {}
    for qid, gold in answers.items():
        ids = by_qid.get(qid, {}).get("passage_ids", [])
        result[qid] = gold_rank([key(pid) for pid in ids] if key else ids, gold)
    return result


def metrics(rank_by_qid):
    values = list(rank_by_qid.values())
    n = len(values)
    hit = lambda k: sum(1 for r in values if r is not None and r <= k) / n if n else 0.0
    return {
        "questions": n,
        "hit@1": hit(1),
        "hit@5": hit(5),
        "hit@10": hit(10),
        "hit@20": hit(20),
        "mrr@10": sum(1 / r for r in values if r is not None and r <= 10) / n if n else 0.0,
    }


def median_or_none(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def compare(first, second):
    """Questions where `second` ranks a correct passage higher / lower / the same as `first`."""
    def score(r):
        return 0 if r is None or r > 10 else 1 / r
    better = sum(1 for q in first if score(second[q]) > score(first[q]))
    worse = sum(1 for q in first if score(second[q]) < score(first[q]))
    return better, worse, len(first) - better - worse


def has_peer_problem(row):
    """A peer failed or was flagged, or a returned passage carries a flag."""
    return (any(p.get("status") != "ok" or p.get("flags") for p in row.get("peers", []))
            or any(row.get("context_flags", [])))


def checks(rows):
    """(peer problems, rerank failed, share of passages from peers or None, median peer seconds or None)."""
    answered = [row for row in rows if "error" not in row]
    origins = [v for row in answered for v in row.get("verification", [])]
    peer_ms = median_or_none([(row.get("timings_ms") or {}).get("peer_retrieve") for row in answered])
    return (sum(has_peer_problem(row) for row in answered),
            sum("rerank_failed" in row.get("flags", []) for row in answered),
            sum(v != "local" for v in origins) / len(origins) if origins else None,
            None if peer_ms is None else peer_ms / 1000)


def read_answers(path):
    """({qid: gold ids}, {qid: article} or None, {qid: site} or None)."""
    rows = read_jsonl(path)
    gold = {row["qid"]: row["passage_ids"] if "passage_ids" in row else [row["passage_id"]] for row in rows}
    articles = {row["qid"]: row["article"] for row in rows} if all("article" in row for row in rows) else None
    sites = {row["qid"]: row["site"] for row in rows} if all("site" in row for row in rows) else None
    return gold, articles, sites


def fmt(value, pattern):
    return "-" if value is None else format(value, pattern)


def table(title, runs, gold, articles, qids):
    """One table over the questions in `qids`; returns {run name: ranks} for those questions."""
    gold = {q: g for q, g in gold.items() if q in qids}
    print(f"\n{title} ({len(gold)} questions)\n")
    print("| Run | Failed | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR@10 | Article Hit@10 | Seconds per question | Rerank seconds |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    all_ranks = {}
    for name, rows in runs.items():
        rows_here = [row for row in rows if row["qid"] in gold]
        rank_by_qid = ranks(rows_here, gold)
        all_ranks[name] = rank_by_qid
        m = metrics(rank_by_qid)
        article_hit = None
        if articles is not None:
            article_hit = metrics(ranks(rows_here, {q: articles[q] for q in gold}, key=article_of))["hit@10"]
        asked = {row["qid"] for row in rows_here}
        failed = sum(1 for row in rows_here if "error" in row) + sum(1 for q in gold if q not in asked)
        seconds = median_or_none([row.get("seconds") for row in rows_here])
        rerank_ms = median_or_none([(row.get("timings_ms") or {}).get("rerank") for row in rows_here])
        # Hit@20 only means something if the run returned more than 10 passages.
        deep = any(len(row.get("passage_ids", [])) > 10 for row in rows_here)
        print(f"| {name} | {failed} | {m['hit@1']:.2f} | {m['hit@5']:.2f} | {m['hit@10']:.2f} | "
              f"{fmt(m['hit@20'] if deep else None, '.2f')} | {m['mrr@10']:.3f} | {fmt(article_hit, '.2f')} | "
              f"{fmt(seconds, '.2f')} | {fmt(rerank_ms / 1000 if rerank_ms else None, '.2f')} |")
    return all_ranks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--answers", required=True)
    p.add_argument("--questions", help="score only these questions (a questions file); default: all answers")
    p.add_argument("--home-site", help="the asking node's site; adds tables for its own and its peers' articles")
    p.add_argument("runs", nargs="+", help="files written by ask_questions.py")
    args = p.parse_args()

    gold, articles, sites = read_answers(args.answers)
    if args.questions:
        asked = [row["qid"] for row in read_jsonl(args.questions)]
        unknown = [q for q in asked if q not in gold]
        if unknown:
            p.error(f"{len(unknown)} questions have no answer, e.g. {unknown[0]!r}")
        gold = {q: gold[q] for q in asked}
    if args.home_site and sites is None:
        p.error("--home-site needs a \"site\" on every line of --answers")
    if args.home_site and args.home_site not in set(sites.values()):
        p.error(f"no question has site {args.home_site!r}")
    runs = {}
    for path in args.runs:
        name = os.path.splitext(os.path.basename(path))[0]
        runs[path if name in runs else name] = read_jsonl(path)  # same file name twice: show the path

    all_ranks = table("All questions", runs, gold, articles, set(gold))
    if args.home_site:
        table(f"Article on the {args.home_site} node", runs, gold, articles,
              {q for q in gold if sites[q] == args.home_site})
        table("Article on a peer", runs, gold, articles, {q for q in gold if sites[q] != args.home_site})

    print("\nChecks\n")
    print("| Run | Peer problems | Rerank failed | From peers | Peer seconds |")
    print("|---|---:|---:|---:|---:|")
    for name, rows in runs.items():
        problems, rerank_failed, from_peers, peer_seconds = checks(rows)
        print(f"| {name} | {problems} | {rerank_failed} | {fmt(from_peers, '.0%')} | {fmt(peer_seconds, '.2f')} |")

    if len(all_ranks) == 2:
        better, worse, same = compare(*all_ranks.values())
        print(f"\nCompared with the first run, the second put a correct passage higher for "
              f"{better} questions, lower for {worse}, and at the same place for {same}.")


if __name__ == "__main__":
    main()
