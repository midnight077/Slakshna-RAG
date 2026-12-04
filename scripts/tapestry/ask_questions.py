"""Send every question to a running node and save what it returns.

    python3 scripts/tapestry/ask_questions.py --api http://127.0.0.1:8645 \
        --questions datasets/tapestry/legal_rag_bench/questions.jsonl \
        --rerank off --out results/tapestry/legal_rag_bench/search_only.jsonl

Each question goes to POST /rag/query. `--scope local` (the default) asks
only the node's own index; `--scope all` also asks its peers, with the peer
retrieval mode given by `--retrieval` (flat, two_round or directory; the
node's own setting if left out). The node takes the `--top-k` most similar
passages; with `--rerank on` the reranker re-scores them, and the best
`--final-k` are returned.

One line is written per question:
    {"qid", "passage_ids": [...best first], "scores", "rerank_scores",
     "reranker", "seconds", "timings_ms", "flags", "retrieval",
     "verification": [...] ("local" or how a peer's passage was checked),
     "node_ids": [...], "context_flags": [[...], ...], "peers": [...]}
or {"qid", "error"} if the query failed. "peers" is the node's own report per
peer (status, passages kept, clusters chosen, flags, timings, bytes). A
warning is printed for any peer problem: a peer that did not answer, a flag
such as score_mismatch, (directory mode) a peer without a fresh directory, or
no peer asked at all although --scope is not local.
Questions already in --out are skipped, so an interrupted run continues where
it stopped (delete the file to start again). Standard library only.

    python3 scripts/tapestry/ask_questions.py --api http://127.0.0.1:8545 \
        --questions datasets/tapestry/evidence_inference/questions_sample100.jsonl \
        --scope all --retrieval directory --rerank off --out results/.../directory_search.jsonl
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


def request_body(question, top_k, final_k, rerank, scope="local", retrieval=None):
    body = {"query": question, "top_k": top_k, "final_k": final_k,
            "scope": scope, "rerank": rerank}
    if retrieval:
        body["retrieval"] = retrieval
    return body


def ask(api, body, timeout):
    body = json.dumps(body).encode()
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
        "retrieval": response.get("retrieval"),
        "verification": [c.get("verification") for c in contexts],
        "node_ids": [c.get("node_id") for c in contexts],
        "context_flags": [c.get("flags", []) for c in contexts],
        "peers": response.get("peers", []),
    }


def peer_problems(row, scope="local"):
    """Short descriptions of everything that went wrong with peers in one answer."""
    problems = []
    if scope != "local" and not row.get("peers"):
        problems.append("no peer was asked (the node knows no peers yet?)")
    for peer in row.get("peers", []):
        name = peer.get("endpoint_id", "?")[:10]
        if peer.get("status") != "ok":
            problems.append(f"peer {name}: {peer.get('status')} {peer.get('error') or ''}".strip())
        problems += [f"peer {name}: {flag}" for flag in peer.get("flags", [])]
        if row.get("retrieval") == "directory" and peer.get("selected_via") == "round1":
            problems.append(f"peer {name}: no fresh directory, used round 1")
    for flags in row.get("context_flags", []):
        problems += [f"passage: {flag}" for flag in flags]
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default="http://127.0.0.1:8645", help="the node's HTTP API")
    p.add_argument("--questions", required=True)
    p.add_argument("--rerank", choices=["on", "off"], required=True)
    p.add_argument("--scope", choices=["local", "all", "peers"], default="local",
                   help="local: only the node's own index; all: also its peers; peers: only its peers")
    p.add_argument("--retrieval", choices=["flat", "two_round", "directory"],
                   help="how peers are asked (default: the node's [rag] retrieval)")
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
    mode = f", retrieval {args.retrieval}" if args.retrieval else ""
    print(f"{len(questions)} questions, {len(done)} already done, {len(todo)} to ask "
          f"(scope {args.scope}{mode}, rerank {args.rerank}).", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    failures = 0
    with_peer_problems = 0
    with open(args.out, "a", encoding="utf-8") as out:
        for number, q in enumerate(todo, start=1):
            started = time.time()
            try:
                body = request_body(q["question"], args.top_k, args.final_k, args.rerank == "on",
                                    args.scope, args.retrieval)
                response = ask(args.api, body, args.timeout)
                row = summarize(q["qid"], response, time.time() - started)
                if args.rerank == "on" and not row["reranker"]:
                    print(f"warning: question {q['qid']} was not reranked (flags: {row['flags']})",
                          file=sys.stderr)
                problems = peer_problems(row, args.scope)
                if problems:
                    with_peer_problems += 1
                    print(f"warning: question {q['qid']}: {'; '.join(problems)}", file=sys.stderr)
            except (urllib.error.URLError, OSError, ValueError) as e:
                detail = e.read().decode(errors="replace") if isinstance(e, urllib.error.HTTPError) else ""
                row = {"qid": q["qid"], "error": f"{e} {detail}".strip()}
                failures += 1
                print(f"question {q['qid']} failed: {row['error']}", file=sys.stderr)
            out.write(json.dumps(row) + "\n")
            out.flush()
            if number % 10 == 0 or number == len(todo):
                print(f"  {number}/{len(todo)} asked", file=sys.stderr)
    print(f"Done; {failures} failed, {with_peer_problems} with peer problems. Saved to {args.out}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
