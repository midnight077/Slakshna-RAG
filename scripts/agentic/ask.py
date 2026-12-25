"""Ask a node one question with agentic RAG and print what happened, step by step.

    python3 scripts/agentic/ask.py --question "Were Scott Derrickson and Ed Wood of the same nationality?"
    python3 scripts/agentic/ask.py --api http://127.0.0.1:18545 --question "..." --no-plan --max-rounds 1
    python3 scripts/agentic/ask.py --question "..." --retrieval flat --scope all
    python3 scripts/agentic/ask.py --question "..." --json > run.json      # the raw response, as JSON

Sends POST /rag/agent and prints, for a human: the plan (question type and
sub-queries, with the ones dropped and why), every search (round, why it was
made, query, where it was sent and why, peers, kept passage ids, time), every
reflection (what was found so far, whether it was enough, next queries, what
was missing), the numbered evidence pool, the answer with its explanation and
checked citations, and the flags, stop reason, usage and timings.
Standard library only.
"""

import argparse
import json
import sys
import urllib.error

from agentic_common import HttpError, request_json


def short(text, limit=120):
    """One line of at most `limit` characters."""
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def yes_no(value):
    return {True: "yes", False: "no"}.get(value, str(value))


def print_dropped(dropped, indent="     "):
    for item in dropped or []:
        print(f"{indent}dropped: {short(item.get('query'), 100)!r} ({item.get('reason')})")


def print_step_problem(step, indent="     "):
    if step.get("error"):
        print(f"{indent}error: {short(step['error'], 300)}")
    if step.get("raw"):
        print(f"{indent}model reply: {short(step['raw'], 300)}")


def print_plan(plan):
    if not plan:
        print("Plan: none")
        return
    kind = f", type {plan['type']}" if plan.get("type") else ""
    print(f"Plan: {plan.get('status')}{kind} ({plan.get('ms', 0)} ms)")
    for number, query in enumerate(plan.get("sub_queries") or [], start=1):
        print(f"  {number}. {query}")
    print_dropped(plan.get("dropped"), "  ")
    print_step_problem(plan, "  ")


def print_searches(searches):
    print(f"Searches ({len(searches)}):")
    for s in searches:
        scope = s.get("scope")
        if s.get("scope_reason"):
            scope = f"{scope} ({s['scope_reason']})"
        print(f"  #{s.get('index')} round {s.get('round')}, {s.get('origin')}, scope {scope}: {short(s.get('query'), 100)!r}")
        print(f"     {s.get('status')}, peers {s.get('peers_ok', 0)} ok / {s.get('peers_asked', 0)} asked / "
              f"{s.get('peers_skipped', 0)} skipped, {s.get('ms', 0)} ms"
              + (f", reranker {s['reranker']}" if s.get("reranker") else ""))
        for peer in s.get("peers") or []:
            if peer.get("status") != "ok":
                print(f"     peer {short(peer.get('endpoint_id'), 16)}: {peer.get('status')}")
        chunks = s.get("chunks") or []
        print(f"     kept ({len(chunks)}): {', '.join(chunks) if chunks else '-'}")
        if s.get("flags"):
            print(f"     flags: {', '.join(s['flags'])}")
        print_step_problem(s)


def print_reflections(reflections):
    print(f"Reflections ({len(reflections)}):")
    for r in reflections:
        print(f"  round {r.get('round')}: {r.get('status')}, sufficient {yes_no(r.get('sufficient'))} "
              f"({r.get('shown', 0)} passages shown, {r.get('ms', 0)} ms)")
        if r.get("found"):
            print(f"     found: {short(r['found'], 200)}")
        if r.get("missing"):
            print(f"     missing: {short(r['missing'], 200)}")
        for query in r.get("next_queries") or []:
            print(f"     next: {short(query, 150)}")
        print_dropped(r.get("dropped"))
        print_step_problem(r)


def print_pool(contexts):
    print(f"Evidence pool ({len(contexts)}; n, label, via, shown, chunk id, text):")
    for c in sorted(contexts, key=lambda c: c.get("n", 0)):
        shown = "shown" if c.get("shown") else "not shown"
        print(f"  [{c.get('n')}] {c.get('label', '-'):<7} {c.get('via', '-'):<8} {shown:<9} {c.get('chunk_id')}  "
              f"{short(c.get('text'), 120)}")


def print_answer(response):
    print(f"Answer: {response.get('answer') or '(none)'}")
    if response.get("explanation"):
        print(f"Explanation: {response['explanation']}")
    citations = response.get("citations") or []
    print(f"Citations ({len(citations)}):")
    for c in citations:
        endpoint = short(c.get("endpoint_id"), 16)
        print(f"  [{c.get('n')}] {c.get('chunk_id')}  endpoint {endpoint}  root v{c.get('root_version')}  "
              f"{c.get('verification')}  (claimed by the holder: node {short(c.get('node_id'), 24)}, "
              f"source {c.get('source')})")
    step = (response.get("trace") or {}).get("answer")
    if step:
        print(f"Answer step: {step.get('status')}, mode {step.get('mode')}, {step.get('attempts')} attempt(s), "
              f"{step.get('shown')} passages shown, {step.get('ms', 0)} ms")
        if step.get("rejected_citations"):
            print(f"     rejected citations: {step['rejected_citations']}")
        if step.get("unlisted_markers"):
            print(f"     [n] markers not in the citation list: {step['unlisted_markers']}")
        print_step_problem(step)


def print_summary(response):
    print(f"Flags: {', '.join(response.get('flags') or []) or '-'}")
    print(f"Stopped: {response.get('stopped')} after {response.get('rounds')} round(s)")
    u = response.get("usage") or {}
    print(f"Usage: {u.get('llm_calls')} LLM calls, {u.get('prompt_tokens')} prompt + {u.get('output_tokens')} "
          f"output tokens, {u.get('searches')} searches ({u.get('search_failures', 0)} failed), "
          f"{u.get('bytes_sent')} bytes sent to peers, {u.get('bytes_received')} received")
    t = response.get("timings_ms") or {}
    print("Timings (ms): " + ", ".join(f"{k} {v}" for k, v in t.items()))
    print(f"Run id: {response.get('run_id')}")


def print_trace(response):
    trace = response.get("trace") or {}
    print_plan(trace.get("plan"))
    print()
    print_searches(trace.get("searches") or [])
    print()
    print_reflections(trace.get("reflections") or [])
    print()
    print_pool(response.get("contexts") or [])
    print()
    print_answer(response)
    print()
    print_summary(response)


def build_body(args):
    body = {"question": args.question}
    for key in ("plan", "max_rounds", "retrieval", "scope"):
        if getattr(args, key) is not None:
            body[key] = getattr(args, key)
    return body


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default="http://127.0.0.1:18545", help="the node's API (default: node 0 of rag_make_configs)")
    p.add_argument("--question", required=True)
    p.add_argument("--plan", dest="plan", action="store_const", const=True, default=None,
                   help="split the question into searches first (default: the node's setting)")
    p.add_argument("--no-plan", dest="plan", action="store_const", const=False,
                   help="round 1 searches only the question")
    p.add_argument("--max-rounds", type=int, help="search rounds, round 1 included (can only lower the node's)")
    p.add_argument("--retrieval", choices=["two_round", "flat", "directory"])
    p.add_argument("--scope", choices=["all", "local", "peers"])
    p.add_argument("--timeout", type=float, default=600, help="seconds to wait for the answer")
    p.add_argument("--json", action="store_true", help="print the raw response instead")
    args = p.parse_args()

    try:
        response = request_json(f"{args.api.rstrip('/')}/rag/agent", build_body(args), timeout=args.timeout)
    except HttpError as e:
        sys.exit(f"the node answered HTTP {e.status}: {e.body}")
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"could not reach {args.api}: {e}")
    if args.json:
        print(json.dumps(response, indent=2, ensure_ascii=False))
    else:
        print_trace(response)


if __name__ == "__main__":
    main()
