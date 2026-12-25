"""Run the agentic RAG evaluation: ask node 0 every question, once per run kind, and save every response.

    # pilot: 10 questions (the first 10 of questions.jsonl are balanced by type and gold location)
    .venv-rag/bin/python scripts/agentic/run_eval.py --configs datasets/agentic/configs/hotpotqa \
        --data datasets/agentic/hotpotqa --runs plain,agent_single,agent --limit 10 --out results/agentic/pilot
    # main run, then the "centralised" baseline in flat mode, then the two references
    .venv-rag/bin/python scripts/agentic/run_eval.py --configs ... --data ... --out results/agentic/main \
        --runs plain,agent_single,plan_only,iterate_only,agent
    .venv-rag/bin/python scripts/agentic/run_eval.py --configs ... --data ... --out results/agentic/main \
        --runs plain,agent_single,agent --retrieval flat
    .venv-rag/bin/python scripts/agentic/run_eval.py --configs ... --data ... --out results/agentic/main --runs closed_book,oracle

The runs (each is a separate pass over the questions, so Ollama never
switches between kinds of prompt from one question to the next):

    plain         POST /rag/query {query, top_k: 8, final_k: 8, retrieval}         today's system
    agent_single  POST /rag/agent {question, retrieval, plan: false, max_rounds: 1}  agent answer step, plain retrieval
    plan_only     POST /rag/agent {question, retrieval, plan: true, max_rounds: 1}   query decomposition only
    iterate_only  POST /rag/agent {question, retrieval, plan: false}                 reflection and follow-ups only
    agent         POST /rag/agent {question, retrieval}                              the whole loop
    closed_book   Ollama /api/chat, no passages                                       what the model knows by itself
    oracle        node 0's sidecar POST /agent/answer with the 2 gold paragraphs     the reader's ceiling

Each pass starts with one warm-up request that is not saved (it loads the
models, so the first question's time is not inflated). Every question then
gives one JSON line in <out>/<run>__<retrieval>.jsonl:
{"id", "run", "retrieval", "request", "response" or "error", "wall_ms"}.
closed_book and oracle do not search, so their files are <run>__none.jsonl.
Re-running the same command skips questions already saved (resume);
--retry-errors asks the failed ones again (the new line replaces the old one
when scoring). <out>/meta.json records nodes.json, the Ollama version, the
model digest, the git commit and the settings of every invocation.
Score with scripts/agentic/score.py. Standard library only.
"""

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

from agentic_common import (ROOT, HttpError, load_corpus, load_manifest, load_questions, log, read_json,
                            read_jsonl, request_json, write_json)

try:
    import tomllib
except ImportError:  # Python older than 3.11, e.g. a server's system python3
    sys.exit("run_eval.py needs Python 3.11 or newer; run it with .venv-rag/bin/python")

# run name -> (where it goes, the fields it adds to the agent request)
RUNS = {
    "plain": ("query", None),
    "agent_single": ("agent", {"plan": False, "max_rounds": 1}),
    "plan_only": ("agent", {"plan": True, "max_rounds": 1}),
    "iterate_only": ("agent", {"plan": False}),
    "agent": ("agent", {}),
    "closed_book": ("closed_book", None),
    "oracle": ("oracle", None),
}
PLAIN_K = 8  # top_k and final_k of the plain run: the same 8 passages the agent's answer step gets
WARMUP_QUESTION = "Which river flows through the city of Paris?"  # not a HotpotQA question
WARMUP_PASSAGE = "Paris: Paris is the capital of France. The Seine flows through the city."
# What a failed request can raise: an HTTP error status, no connection or a
# timeout (OSError), a reply cut short (HTTPException), or a reply that is not JSON.
REQUEST_ERRORS = (HttpError, OSError, http.client.HTTPException, ValueError)
BUSY_RETRIES = 4  # a 429 "agent busy" means an earlier run is still finishing on the node
BUSY_WAIT_SECS = 15

CLOSED_BOOK_SYSTEM = (
    "Answer the question from your own knowledge; no documents are given. "
    "Reply with a short answer only: a name, a date, a number, or exactly yes or no. "
    "If you do not know, answer \"unknown\"."
)
CLOSED_BOOK_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
ORACLE_SETTINGS = {"passage_chars": 4000, "context_chars": 8000, "model": None, "max_tokens": 384,
                   "timeout_secs": 120}


# ---------------------------------------------------------------- set-up

def resolve(path):
    """A path from nodes.json: as written (relative to where the script runs), else from the repository root."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(ROOT, path)


def load_targets(configs):
    """Where each kind of request goes: node 0's API, its sidecar, Ollama, and the model name."""
    nodes = read_json(os.path.join(configs, "nodes.json"))
    node0 = nodes["nodes"][0]
    with open(resolve(node0["config"]), "rb") as f:
        rag = tomllib.load(f).get("rag", {})
    return {
        "api": node0["api"].rstrip("/"),
        "sidecar": f"http://127.0.0.1:{rag.get('sidecar_port', 8600)}",
        "ollama": rag.get("generator_url", "http://127.0.0.1:11434").rstrip("/"),
        "model": nodes.get("generator_model") or rag.get("generator_model") or "qwen2.5:1.5b",
        "nodes": nodes,
    }


def read_ids(path):
    """Question ids from a JSON list, a .jsonl with "id" fields (e.g. injection.jsonl), or one id per line."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.lstrip().startswith("["):
        return [str(x) for x in json.loads(text)]
    ids = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            ids.append(str(json.loads(line)["id"]) if line.startswith("{") else line)
    return ids


def select_questions(questions, ids_file=None, limit=None, reverse=False):
    """The questions to ask; `reverse` asks the same ones, last first."""
    if ids_file:
        wanted = set(read_ids(ids_file))
        unknown = wanted - {q["id"] for q in questions}
        if unknown:
            log(f"warning: {len(unknown)} ids in {ids_file} are not in questions.jsonl")
        questions = [q for q in questions if q["id"] in wanted]
    chosen = questions[:limit] if limit else questions
    return chosen[::-1] if reverse else chosen


# ---------------------------------------------------------------- requests

def closed_book_body(question, model):
    return {
        "model": model, "stream": False, "format": CLOSED_BOOK_SCHEMA,
        "messages": [{"role": "system", "content": CLOSED_BOOK_SYSTEM},
                     {"role": "user", "content": f'Question: {question}\nReply as JSON: {{"answer": "..."}}'}],
        "options": {"temperature": 0, "seed": 0, "num_predict": 64},
    }


def oracle_body(question, passages):
    return {"question": question,
            "passages": [{"n": n, "label": "local", "text": text} for n, text in enumerate(passages, start=1)],
            **ORACLE_SETTINGS}


def build_request(run, retrieval, question_text, targets, gold_texts=None):
    """(url, body) of one request, exactly as the table in the module docstring says."""
    kind, overrides = RUNS[run]
    if kind == "query":
        return (f"{targets['api']}/rag/query",
                {"query": question_text, "top_k": PLAIN_K, "final_k": PLAIN_K, "retrieval": retrieval})
    if kind == "agent":
        # The same passage budget as plain, stated outright: if the node's
        # config is lower it answers 400 (overrides may only lower), so a
        # mismatch fails loudly instead of quietly comparing different pools.
        body = {"question": question_text, "retrieval": retrieval,
                "top_k": PLAIN_K, "per_query_k": PLAIN_K, "answer_k": PLAIN_K, **overrides}
        return f"{targets['api']}/rag/agent", body
    if kind == "closed_book":
        return f"{targets['ollama']}/api/chat", closed_book_body(question_text, targets["model"])
    return f"{targets['sidecar']}/agent/answer", oracle_body(question_text, gold_texts or [WARMUP_PASSAGE])


def parse_closed_book(reply):
    """Keep Ollama's reply and add `answer` (from its JSON; the raw text if that fails) and token counts."""
    content = (reply.get("message") or {}).get("content", "")
    answer, parsed = content.strip(), False
    outermost = re.search(r"\{.*\}", content, re.DOTALL)  # in case the JSON is wrapped in other text
    for candidate in [content] + ([outermost.group(0)] if outermost else []):
        try:
            value = json.loads(candidate)["answer"]
        except (TypeError, ValueError, KeyError):
            continue
        if isinstance(value, str):
            answer, parsed = value.strip(), True
            break
    return {"answer": answer, "parsed": parsed, "prompt_tokens": reply.get("prompt_eval_count"),
            "output_tokens": reply.get("eval_count"), "ollama": reply}


def send(run, url, body, timeout):
    """One request; waits and retries while the node says the agent is busy (HTTP 429)."""
    for attempt in range(BUSY_RETRIES + 1):
        try:
            reply = request_json(url, body, timeout=timeout)
            return parse_closed_book(reply) if RUNS[run][0] == "closed_book" else reply
        except HttpError as e:
            if e.status != 429 or attempt == BUSY_RETRIES:
                raise
            log(f"  node busy (429); waiting {BUSY_WAIT_SECS} s")
            time.sleep(BUSY_WAIT_SECS)


def describe_error(error):
    if isinstance(error, HttpError):
        return {"type": "http", "status": error.status, "body": error.body}
    if isinstance(error, TimeoutError) or "timed out" in str(error):
        return {"type": "timeout", "message": str(error)}
    return {"type": type(error).__name__, "message": str(error)}


def refused(error):
    """True when nothing listens on the port: the node or sidecar is down, so stop instead of failing every question."""
    reason = getattr(error, "reason", error)
    return isinstance(reason, ConnectionRefusedError)


# ---------------------------------------------------------------- passes

def done_ids(path, retry_errors):
    """Ids already saved in `path` (the last line per id counts).

    With retry_errors, failed ones are not done: requests that failed, and
    responses whose answer step failed (the node still returns the evidence).
    """
    if not os.path.exists(path):
        return set()
    latest = {row["id"]: row for row in read_jsonl(path)}
    if not retry_errors:
        return set(latest)
    return {qid for qid, row in latest.items() if "response" in row and not answer_step_failed(row["response"])}


def answer_step_failed(response):
    """An agent response flagged `answer_failed`, or a sidecar reply (oracle) that was not usable."""
    response = response or {}
    return "answer_failed" in (response.get("flags") or []) or response.get("ok") is False


def format_secs(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


def run_pass(run, retrieval, questions, targets, corpus, args):
    """Ask every question not yet saved; return the number that failed or were not asked."""
    path = os.path.join(args.out, f"{run}__{retrieval}.jsonl")
    done = done_ids(path, args.retry_errors)
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        log(f"{run} {retrieval}: all {len(questions)} questions already saved in {path}")
        return 0
    log(f"{run} {retrieval}: {len(todo)} to ask ({len(questions) - len(todo)} already saved), warming up")
    url, body = build_request(run, retrieval, WARMUP_QUESTION, targets)
    try:
        send(run, url, body, args.timeout)
    except REQUEST_ERRORS as e:
        log(f"{run} {retrieval}: the warm-up request failed ({describe_error(e)}); skipping this run")
        return len(todo)
    failures = 0
    started = time.time()
    with open(path, "a", encoding="utf-8") as out:
        for number, question in enumerate(todo, start=1):
            gold_texts = [corpus[pid]["content"] for pid in question["gold_ids"]] if run == "oracle" else None
            url, body = build_request(run, retrieval, question["question"], targets, gold_texts)
            row = {"id": question["id"], "run": run, "retrieval": retrieval, "request": body}
            asked = time.time()
            try:
                row["response"] = send(run, url, body, args.timeout)
            except REQUEST_ERRORS as e:
                if refused(e):
                    log(f"{run} {retrieval}: {url} refused the connection; is the node running? Stopping this run")
                    return failures + len(todo) - number + 1
                row["error"] = describe_error(e)
                failures += 1
            row["wall_ms"] = round((time.time() - asked) * 1000)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            each = (time.time() - started) / number
            status = f" ERROR {row['error'].get('status') or row['error']['type']}" if "error" in row else ""
            log(f"{run} {retrieval}: {number}/{len(todo)} {question['id']} {row['wall_ms'] / 1000:.1f} s{status} "
                f"(mean {each:.1f} s, ETA {format_secs(each * (len(todo) - number))})")
    return failures


# ---------------------------------------------------------------- meta.json

def try_get(url):
    try:
        return request_json(url, timeout=10)
    except REQUEST_ERRORS:
        return None


def model_digest(tags, model):
    """The digest of `model` in Ollama's /api/tags list ("name" may carry an implicit ":latest")."""
    names = {model, model if ":" in model else model + ":latest"}
    for entry in (tags or {}).get("models", []):
        if entry.get("name") in names or entry.get("model") in names:
            return entry.get("digest")
    return None


def git(*arguments):
    try:
        return subprocess.run(["git", *arguments], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        return None


def write_meta(args, targets, data_manifest, run_names):
    path = os.path.join(args.out, "meta.json")
    meta = read_json(path) if os.path.exists(path) else {"invocations": []}
    version = try_get(f"{targets['ollama']}/api/version")
    environment = {
        "ollama_version": (version or {}).get("version"),
        "model": targets["model"],
        "model_digest": model_digest(try_get(f"{targets['ollama']}/api/tags"), targets["model"]),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
    }
    meta.update(environment)
    meta["nodes"] = targets["nodes"]
    meta["data"] = {"path": args.data, "parameters": data_manifest.get("parameters"),
                    "revision": (data_manifest.get("source") or {}).get("revision")}
    meta["invocations"].append({
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv, "runs": run_names, "retrieval": args.retrieval, "limit": args.limit,
        "ids_file": args.ids_file, "timeout": args.timeout, "retry_errors": args.retry_errors,
        "api": targets["api"], "sidecar": targets["sidecar"], "ollama": targets["ollama"],
        "plain_k": PLAIN_K, "oracle_settings": ORACLE_SETTINGS, **environment,
    })
    write_json(path, meta)
    if environment["ollama_version"] is None:
        log(f"warning: could not read the Ollama version from {targets['ollama']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", required=True, help="folder with nodes.json; questions go to node 0")
    p.add_argument("--data", required=True, help="folder written by prepare_hotpotqa.py")
    p.add_argument("--runs", default="plain,agent_single,agent", help=f"comma list of: {', '.join(RUNS)}")
    p.add_argument("--retrieval", choices=["two_round", "flat"], default="two_round")
    p.add_argument("--limit", type=int, help="ask only the first N questions")
    p.add_argument("--ids-file", help="ask only these ids (JSON list, .jsonl with an id field, or one per line)")
    p.add_argument("--reverse", action="store_true",
                   help="ask the same questions in reverse order (another --out folder; see repeat_noise.py)")
    p.add_argument("--out", required=True, help="results folder")
    p.add_argument("--timeout", type=float, default=600, help="seconds per request")
    p.add_argument("--retry-errors", action="store_true", help="ask again the questions whose saved line is an error")
    args = p.parse_args()

    run_names = [name.strip() for name in args.runs.split(",") if name.strip()]
    unknown = [name for name in run_names if name not in RUNS]
    if unknown:
        p.error(f"unknown runs {unknown}; choose from {', '.join(RUNS)}")
    targets = load_targets(args.configs)
    manifest = load_manifest(args.data)
    # Questions go to node 0; the data's local/remote labels and leak test
    # assume the same node.
    ask_node = manifest["parameters"].get("ask_node", 0)
    if ask_node != 0:
        p.error(f"the data was prepared with --ask-node {ask_node}, but questions go to node 0; "
                "prepare it again with --ask-node 0")
    questions = select_questions(load_questions(args.data), args.ids_file, args.limit, args.reverse)
    corpus = load_corpus(args.data, manifest["parameters"]["nodes"]) if "oracle" in run_names else {}
    os.makedirs(args.out, exist_ok=True)
    write_meta(args, targets, manifest, run_names)
    log(f"{len(questions)} questions; node {targets['api']}, sidecar {targets['sidecar']}, "
        f"Ollama {targets['ollama']} ({targets['model']})")

    failures = 0
    for run in run_names:
        retrieval = args.retrieval if RUNS[run][0] in ("query", "agent") else "none"
        failures += run_pass(run, retrieval, questions, targets, corpus, args)
    if failures:
        sys.exit(f"{failures} questions failed or were not asked; run again (with --retry-errors for the failed ones)")


if __name__ == "__main__":
    main()
