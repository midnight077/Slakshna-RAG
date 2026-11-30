"""Send every question to a running node and save what it returns.

    python3 scripts/tapestry/ask_questions.py --api http://127.0.0.1:8645 \
        --questions datasets/tapestry/legal_rag_bench/questions.jsonl \
        --rerank off --out results/tapestry/legal_rag_bench/search_only.jsonl

Each question goes to POST /rag/query with "scope": "local" (only the node's
own index, never other nodes). The node takes the `--top-k` most similar
passages; with `--rerank on` the reranker re-scores them, and the best
`--final-k` are returned.

One line is written per question:
    {"qid", "passage_ids": [...best first], "scores", "rerank_scores",
     "reranker", "seconds", "timings_ms", "flags"}
or {"qid", "error"} if the query failed. Questions already in --out are
skipped, so an interrupted run continues where it stopped (delete the file
to start again). Standard library only.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ask(api, question, top_k, final_k, rerank, timeout):
    body = json.dumps({"query": question, "top_k": top_k, "final_k": final_k,
                       "scope": "local", "rerank": rerank}).encode()
    request = urllib.request.Request(api.rstrip("/") + "/rag/query", data=body,
                                     headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def summarize(qid, response, seconds):
    contexts = response.get("contexts", [])
    return {
        "qid": qid,
        "passage_ids": [c["chunk_id"] for c in contexts],
        "scores": [c.get("score") for c in contexts],
        "rerank_scores": [c.get("rerank_score") for c in contexts],
        "reranker": response.get("reranker"),
        "seconds": round(seconds, 3),
        "timings_ms": response.get("timings_ms"),
        "flags": response.get("flags", []),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default="http://127.0.0.1:8645", help="the node's HTTP API")
    p.add_argument("--questions", required=True)
    p.add_argument("--rerank", choices=["on", "off"], required=True)
    p.add_argument("--top-k", type=int, default=20, help="passages found by search (and reranked)")
    p.add_argument("--final-k", type=int, default=10, help="passages returned")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    p.add_argument("--timeout", type=float, default=300, help="seconds to wait for one answer")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    questions = read_jsonl(args.questions)
    if args.limit:
        questions = questions[:args.limit]
    done = {row["qid"] for row in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [q for q in questions if q["qid"] not in done]
    print(f"{len(questions)} questions, {len(done)} already done, {len(todo)} to ask "
          f"(rerank {args.rerank}).", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    failures = 0
    with open(args.out, "a", encoding="utf-8") as out:
        for number, q in enumerate(todo, start=1):
            started = time.time()
            try:
                response = ask(args.api, q["question"], args.top_k, args.final_k,
                               args.rerank == "on", args.timeout)
                row = summarize(q["qid"], response, time.time() - started)
                if args.rerank == "on" and not row["reranker"]:
                    print(f"warning: question {q['qid']} was not reranked (flags: {row['flags']})",
                          file=sys.stderr)
            except (urllib.error.URLError, OSError, ValueError) as e:
                detail = e.read().decode(errors="replace") if isinstance(e, urllib.error.HTTPError) else ""
                row = {"qid": q["qid"], "error": f"{e} {detail}".strip()}
                failures += 1
                print(f"question {q['qid']} failed: {row['error']}", file=sys.stderr)
            out.write(json.dumps(row) + "\n")
            out.flush()
            if number % 10 == 0 or number == len(todo):
                print(f"  {number}/{len(todo)} asked", file=sys.stderr)
    print(f"Done; {failures} failed. Saved to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
