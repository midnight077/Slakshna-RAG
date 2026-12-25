"""Write the configs for N RAG nodes on one machine that all know each other.

    python3 scripts/rag_make_configs.py --nodes 5 --name book \
        --out m9-configs/book --data-root m9-data/book --embedding-model BAAI/bge-base-en-v1.5

Each node gets its own ports, data_dir and sidecar port; discovery is off and
`network.peers` lists every other node as <EndpointId>@127.0.0.1:<port>, so
every node asks all N-1 others. EndpointIds only
exist once a node has an identity, so the configs are written twice: first
without peers, then each node's identity is created with
`iiitd --print-endpoint-id`, then the peers are filled in. The identity lives
in data_dir, so re-running keeps the same ids.

Also writes nodes.json (index, EndpointId, API URL, adversary, and the
models and agent settings) for the cluster script and the evaluation.
`--adversary` makes one node misbehave (experiments only, src/rag/adversary.rs).

For agentic RAG (scripts/agentic/), the nodes also need a language model and
the `[rag.agent]` table, and each node reads its own corpus folder:

    python3 scripts/rag_make_configs.py --nodes 2 --name hotpotqa \
        --out datasets/agentic/configs/hotpotqa --data-root datasets/agentic/nodes/hotpotqa \
        --embedding-model BAAI/bge-small-en-v1.5 --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
        --generator ollama --agent --agent-set passage_chars=2000 --agent-set context_chars=7000 \
        --corpus-root datasets/agentic/hotpotqa

`--generator ollama` makes the nodes write answers with Ollama
(`--generator-model`); `--agent` adds `[rag.agent]` with `enabled = true`, and
each `--agent-set key=value` adds one more key to it (numbers, true/false, or
text); `--corpus-root R` gives node i `corpus_dir = R/node<i>`. Without these
flags the configs are exactly what they were before.
Standard library only.
"""

import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ADVERSARIES = ["none", "tamper_text", "inflate_score", "fake_centroid", "hide_cluster", "equivocate"]
# The keys the node accepts in [rag.agent] (src/config.rs, AgentConfig). The
# node refuses unknown keys, so a misspelt --agent-set key gets a warning here.
AGENT_KEYS = [
    "enabled", "model", "max_rounds", "max_sub_queries", "max_followups", "max_searches", "max_llm_calls",
    "deadline_secs", "step_timeout_secs", "max_concurrent_runs", "search_concurrency", "per_query_k",
    "keep_question", "keep_per_query", "answer_k", "passage_chars", "context_chars", "max_query_chars",
    "peer_query_chars", "leak_run_words", "followups_to_peers", "plan_tokens", "reflect_tokens", "answer_tokens",
]
STRING_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}


def toml_string(text):
    """A TOML basic string. Same escapes as JSON for plain ASCII text, but characters
    outside ASCII are written as they are: JSON would write an emoji as two
    "\\ud83d\\ude00" halves, which TOML does not accept."""
    out = []
    for ch in text:
        if ch in STRING_ESCAPES:
            out.append(STRING_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    return toml_string(str(value))


def parse_setting(text):
    """Turn one --agent-set "key=value" into (key, value): an int, a float, true/false, or else text."""
    key, sep, raw = text.partition("=")
    key = key.strip()
    if not sep or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ValueError(f"--agent-set wants key=value with a plain key, got {text!r}")
    if raw in ("true", "false"):
        return key, raw == "true"
    for kind in (int, float):
        try:
            return key, kind(raw)
        except ValueError:
            pass
    return key, raw


def render(sections):
    """TOML text for {section name: {key: value}}, sections in order.

    A dotted name such as "rag.agent" becomes the nested table [rag.agent].
    TOML puts every key below a header into that header's table, so a nested
    table must come after the last key of its parent (node_config keeps it
    right after [rag]).
    """
    lines = ["# Written by scripts/rag_make_configs.py; edit that script, not this file.", ""]
    for name, values in sections.items():
        lines.append(f"[{name}]")
        lines.extend(f"{key} = {toml_value(value)}" for key, value in values.items())
        lines.append("")
    return "\n".join(lines)


def agent_section(args):
    """The [rag.agent] table, or None without --agent."""
    if not args.agent:
        return None
    return {"enabled": True, **dict(args.agent_settings)}


def node_config(args, i, peers, allowed):
    sections = {
        "federation": {"id": args.federation_id or f"slakshna-m9-{args.name}", "name": f"SLAKSHNA M9 {args.name}"},
        "training": {"enabled": False},
        "node": {"id": f"m9-{args.name}-node{i}", "data_dir": os.path.join(args.data_root, f"node{i}")},
        "network": {
            "host": "127.0.0.1",  # the HTTP API stays on this machine
            "p2p_port": args.p2p_port + i,
            "api_port": args.api_port + i,
            "ws_port": args.ws_port + i,
            "peers": peers,
            "allowed_peers": allowed,
        },
        "rag": {
            "enabled": True,
            "sidecar_port": args.sidecar_port + i,
            "python": args.python,
            "embedding_model": args.embedding_model,
            # "none": contexts only, answers come from scripts/m9/answer.py; "ollama": the node answers.
            "generator": args.generator,
            "top_k": args.k,
            "final_k": args.k,
            "max_clusters": args.max_clusters,
            "chunks_per_cluster": args.chunks_per_cluster,
            "select_timeout_ms": args.select_timeout_ms,
            "peer_timeout_ms": args.peer_timeout_ms,
            "max_message_bytes": args.max_message_bytes,
            "directory": True,
            "rerank": not args.no_rerank,
            "reranker_model": args.reranker_model,
            "rerank_candidates": args.rerank_candidates,
            "adversary": args.adversary if i == args.adversary_node else "none",
        },
        "discovery": {"mdns": False, "dht": False, "dns": False, "relay": False},
        "logging": {"level": "info"},
    }
    if args.generator == "ollama":
        # The model goes right after `generator`, so the two read together in the file.
        items = list(sections["rag"].items())
        at = [key for key, _ in items].index("generator")
        items.insert(at + 1, ("generator_model", args.generator_model))
        if args.generator_url:
            items.insert(at + 2, ("generator_url", args.generator_url))
        sections["rag"] = dict(items)
    if args.corpus_root:
        sections["rag"]["corpus_dir"] = os.path.join(args.corpus_root, f"node{i}")
    agent = agent_section(args)
    if agent is None:
        return sections
    # [rag.agent] goes right after [rag] (see render).
    ordered = {}
    for name, values in sections.items():
        ordered[name] = values
        if name == "rag":
            ordered["rag.agent"] = agent
    return ordered


def write_configs(args, peers_of, allowed):
    paths = []
    for i in range(args.nodes):
        path = os.path.join(args.out, f"node{i}.toml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(render(node_config(args, i, peers_of(i), allowed)))
        paths.append(path)
    return paths


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nodes", type=int, default=5)
    p.add_argument("--name", required=True, help="run name, e.g. the shard scheme; used in the federation id")
    p.add_argument("--out", required=True, help="folder for node<i>.toml and nodes.json")
    p.add_argument("--data-root", required=True, help="node i keeps its identity and index in <data-root>/node<i>")
    p.add_argument("--federation-id", help="default: slakshna-m9-<name>")
    p.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--python", default=".venv-rag/bin/python")
    p.add_argument("--binary", default="target/release/iiitd")
    p.add_argument("--p2p-port", type=int, default=9100, help="node i uses this + i (UDP)")
    p.add_argument("--api-port", type=int, default=18545)
    p.add_argument("--ws-port", type=int, default=18645)
    p.add_argument("--sidecar-port", type=int, default=18600)
    p.add_argument("--k", type=int, default=8, help="top_k and final_k")
    p.add_argument("--max-clusters", type=int, default=4)
    p.add_argument("--chunks-per-cluster", type=int, default=8)
    p.add_argument("--select-timeout-ms", type=int, default=5000)
    p.add_argument("--peer-timeout-ms", type=int, default=15000)
    p.add_argument("--max-message-bytes", type=int, default=4 * 1024 * 1024)
    p.add_argument("--reranker-model", default="ncbi/MedCPT-Cross-Encoder",
                   help="cross-encoder each node's sidecar loads for reranking")
    p.add_argument("--rerank-candidates", type=int, default=40,
                   help="best pooled chunks (by similarity) the reranker scores")
    p.add_argument("--no-rerank", action="store_true",
                   help="queries keep the similarity order unless they ask for \"rerank\": true")
    p.add_argument("--adversary", default="none", choices=ADVERSARIES)
    p.add_argument("--adversary-node", type=int, default=-1, help="index of the misbehaving node")
    p.add_argument("--generator", choices=["none", "ollama"], default="none",
                   help="\"none\": contexts only (the default); \"ollama\": nodes write answers with Ollama")
    p.add_argument("--generator-model", default="qwen2.5:1.5b", help="Ollama model, with --generator ollama")
    p.add_argument("--generator-url", help="address of the Ollama server, with --generator ollama "
                                           "(default: the node's own default, http://127.0.0.1:11434)")
    p.add_argument("--agent", action="store_true", help="add [rag.agent] with enabled = true (agentic RAG)")
    p.add_argument("--agent-set", action="append", default=[], metavar="KEY=VALUE",
                   help="one more [rag.agent] key, e.g. passage_chars=2000; repeat for more")
    p.add_argument("--corpus-root", help="node i gets rag.corpus_dir = <corpus-root>/node<i>")
    return p


def parse_args(argv=None):
    """Parse and check the command line; `argv` lets the tests pass their own."""
    p = build_parser()
    args = p.parse_args(argv)
    if args.adversary != "none" and not 0 <= args.adversary_node < args.nodes:
        p.error("--adversary needs --adversary-node in [0, nodes)")
    if args.adversary_node == 0:
        print("warning: node 0 is the one queries are sent to; an attacker there attacks only itself",
              file=sys.stderr)
    if args.agent_set and not args.agent:
        p.error("--agent-set needs --agent")
    try:
        args.agent_settings = [parse_setting(text) for text in args.agent_set]
    except ValueError as e:
        p.error(str(e))
    for key, _ in args.agent_settings:
        if key not in AGENT_KEYS:
            print(f"warning: [rag.agent] key {key!r} is not one the node knows ({', '.join(AGENT_KEYS)}); "
                  "the node will refuse to start", file=sys.stderr)
    if args.agent and args.generator != "ollama":
        print("warning: the node's agent needs --generator ollama", file=sys.stderr)
    return args


def main():
    args = parse_args()

    os.makedirs(args.out, exist_ok=True)
    paths = write_configs(args, lambda i: [], [])
    ids = []
    for path in paths:
        result = subprocess.run([os.path.join(ROOT, args.binary) if not os.path.isabs(args.binary) else args.binary,
                                 "--config", path, "--print-endpoint-id"],
                                capture_output=True, text=True, cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"could not create the identity for {path}:\n{result.stderr}")
        ids.append(result.stdout.strip().splitlines()[-1])
    if len(set(ids)) != len(ids):
        sys.exit(f"two nodes got the same EndpointId ({ids}); do they share a data_dir?")

    write_configs(args, lambda i: [f"{ids[j]}@127.0.0.1:{args.p2p_port + j}" for j in range(args.nodes) if j != i], ids)
    nodes = [{
        "index": i, "config": paths[i], "endpoint_id": ids[i],
        "api": f"http://127.0.0.1:{args.api_port + i}",
        "data_dir": os.path.join(args.data_root, f"node{i}"),
        "adversary": args.adversary if i == args.adversary_node else "none",
    } for i in range(args.nodes)]
    if args.corpus_root:
        for node in nodes:
            node["corpus_dir"] = os.path.join(args.corpus_root, f"node{node['index']}")
    summary = {
        "name": args.name, "embedding_model": args.embedding_model,
        "rerank": not args.no_rerank, "reranker_model": args.reranker_model,
        "generator": args.generator,
        "generator_model": args.generator_model if args.generator == "ollama" else None,
        "agent": agent_section(args), "corpus_root": args.corpus_root,
        "nodes": nodes,
    }
    with open(os.path.join(args.out, "nodes.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    for node in nodes:
        print(f"node{node['index']}: {node['endpoint_id']}  {node['api']}  adversary={node['adversary']}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
