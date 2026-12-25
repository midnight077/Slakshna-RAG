"""Build the HotpotQA test set for agentic RAG: asked questions, and a corpus split over N nodes.

    python3 scripts/agentic/prepare_hotpotqa.py          # 200 questions, 1000 background, 2 nodes
    python3 scripts/agentic/prepare_hotpotqa.py --out datasets/agentic/hp4 --nodes 4 --questions 100

HotpotQA's questions each need two Wikipedia paragraphs (the two "gold"
paragraphs) and come with eight look-alike "distractor" paragraphs. The test
puts the two gold paragraphs of every asked question on DIFFERENT nodes, so no
node can find both by itself. What the script does, in order:

1. Fetch the distractor validation split (7,405 questions) once from Hugging
   Face's dataset-rows API and keep it gzip-compressed in <out>/raw/, with the
   dataset revision. Later runs read that copy without the network
   (--refetch downloads it again).
2. Sample the asked questions (seeded): half bridge, half comparison.
   A *bridge* question goes through a middle entity ("the director of film X
   was born where?"); a *comparison* question compares two things.
3. Add the paragraphs of M other "background" questions, so each question
   competes with many paragraphs instead of only its own ten.
4. Give each paragraph an id: "hp-" + 12 hex digits of the SHA-1 of its title.
   A title met twice must have the same text; if not, that title's
   paragraphs get ids from title + text instead (counted in the manifest).
   HotpotQA writes some titles with HTML escapes ("Kenan &amp; Kel"); they
   are turned back into plain characters first, everywhere.
5. Place paragraphs on nodes. The gold paragraphs of all asked questions form
   a graph (one edge per question); a breadth-first colouring gives the two
   ends of each edge different nodes. A question whose edge cannot be
   coloured (e.g. three questions whose gold pairs form a triangle, with two
   nodes) is dropped and counted. For a bridge question the "hop-2"
   paragraph is the gold paragraph whose title appears in the other one's
   text (the middle entity); each connected group of the graph is flipped so
   that this paragraph sits on the asking node for half of the bridge
   questions ("local") and on another node for the other half ("remote").
   Distractor and background paragraphs are spread at random (seeded); a
   paragraph that is gold for an asked question always follows the colouring.
6. Write (all in --out):
       node<i>/hotpotqa.jsonl  one paragraph per line: {"id", "title", "content"},
                               content "<title>: <text>" (the node's corpus folder)
       questions.jsonl         the asked questions (fields below)
       paragraphs.jsonl        {"id", "title", "node", "role"} for every paragraph
       manifest.json           parameters, counts per node, dropped questions and why,
                               revision, fetch time, the longest paragraph

questions.jsonl fields: id, question, answer, answer_type ("yes_no" or "span"),
type, level, gold_titles, gold_ids, gold_nodes, hop2_id, hop2_rule (how the
hop-2 paragraph was found), gold_location ("local"/"remote"; null for
comparison). The questions are written interleaved (bridge and comparison
alternate, and bridge questions alternate local and remote), so the first n
of them are a balanced sample: `run_eval.py --limit 10` is a fair pilot.

Standard library only.
"""

import argparse
import gzip
import hashlib
import html
import http.client
import itertools
import json
import os
import random
import re
import subprocess
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone

from agentic_common import (CORPUS_FILE, HttpError, answer_type, log, read_json, request_json, write_json,
                            write_jsonl)

DATASET = "hotpotqa/hotpot_qa"
CONFIG = "distractor"
SPLIT = "validation"
ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=hotpotqa/hotpot_qa"
            "&config=distractor&split=validation&offset={offset}&length={length}")
INFO_URL = "https://huggingface.co/api/datasets/hotpotqa/hotpot_qa"
PAGE = 100  # the most rows the API returns per request
RAW_ROWS = "validation.jsonl.gz"
RAW_INFO = "fetch.json"


# ---------------------------------------------------------------- fetching

def fetch_json(url, attempts=8, timeout=60):
    """GET a JSON document, retrying with a growing wait when the server is busy or the network fails."""
    for attempt in range(1, attempts + 1):
        try:
            return request_json(url, timeout=timeout)
        except HttpError as e:
            # 429 = too many requests (the free API limits the rate); 5xx = trouble on the server.
            error, retry = f"HTTP {e.status}", e.status == 429 or e.status >= 500
        except (OSError, http.client.HTTPException, ValueError) as e:  # network error, cut reply, bad JSON
            error, retry = e, True
        if not retry or attempt == attempts:
            raise RuntimeError(f"could not fetch {url}: {error}")
        wait = min(60, 2 ** attempt)
        log(f"  fetch failed ({error}); retrying in {wait} s (attempt {attempt}/{attempts})")
        time.sleep(wait)


def fetch_split():
    """Every row of the split, as flat dicts with their `row_idx`, and a description of the fetch."""
    started = time.time()
    info = fetch_json(INFO_URL)
    page = fetch_json(ROWS_URL.format(offset=0, length=PAGE))
    total = page["num_rows_total"]
    rows = []
    offset = 0
    while True:
        for item in page["rows"]:
            if item.get("truncated_cells"):
                raise RuntimeError(f"row {item['row_idx']} came back cut short ({item['truncated_cells']})")
            row = dict(item["row"])
            row["row_idx"] = item["row_idx"]
            rows.append(row)
        offset += PAGE
        if offset >= total:
            break
        if (offset // PAGE) % 10 == 0:
            log(f"  fetched {offset}/{total} rows")
        time.sleep(0.2)  # be gentle with a free service
        page = fetch_json(ROWS_URL.format(offset=offset, length=PAGE))
    if [row["row_idx"] for row in rows] != list(range(total)):
        raise RuntimeError("the fetched rows are not exactly 0..N-1; fetch again with --refetch")
    meta = {
        "dataset": DATASET, "config": CONFIG, "split": SPLIT,
        "revision": info.get("sha"), "last_modified": info.get("lastModified"),
        "rows": total, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fetch_seconds": round(time.time() - started, 1),
        "source": ROWS_URL.format(offset="<offset>", length=PAGE),
    }
    return rows, meta


def load_or_fetch(raw_dir, refetch=False):
    """(rows, fetch description, came from the cache?). Fetches once, then reads the gzip copy."""
    rows_path, info_path = os.path.join(raw_dir, RAW_ROWS), os.path.join(raw_dir, RAW_INFO)
    if not refetch and os.path.exists(rows_path) and os.path.exists(info_path):
        meta = read_json(info_path)
        with gzip.open(rows_path, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) == meta["rows"]:
            log(f"using the saved copy in {raw_dir} ({len(rows)} rows, revision {meta['revision']})")
            return rows, meta, True
        log("the saved copy is incomplete; fetching again")
    log(f"fetching {DATASET} ({CONFIG}, {SPLIT}) from the Hugging Face dataset-rows API")
    rows, meta = fetch_split()
    os.makedirs(raw_dir, exist_ok=True)
    tmp = rows_path + ".part"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, rows_path)
    write_json(info_path, meta)
    log(f"saved {len(rows)} rows in {meta['fetch_seconds']} s to {rows_path}")
    return rows, meta, False


# ---------------------------------------------------------------- paragraphs

def paragraph_text(sentences):
    """Join a paragraph's sentences. HotpotQA sentences keep their own leading spaces, so no separator.

    White space is squeezed to single spaces: some copies of a paragraph
    differ only in a non-breaking space, and would otherwise count as two
    paragraphs and could end up on both nodes.
    """
    return " ".join("".join(sentences).split())


def paragraph_content(title, text):
    """The text a node indexes: the title first, so a search for the entity finds its paragraph."""
    return f"{title}: {text}"


def title_id(title):
    return "hp-" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:12]


def title_text_id(title, text):
    return "hp-" + hashlib.sha1((title + "\n" + text).encode("utf-8")).hexdigest()[:12]


def clean_title(title):
    """HotpotQA keeps HTML escapes in some titles: "Kenan &amp; Kel" -> "Kenan & Kel"."""
    return html.unescape(title)


def context_paragraphs(row):
    """[(title, text)] of a question's ten paragraphs, in the dataset's order."""
    return [(clean_title(title), paragraph_text(sentences))
            for title, sentences in zip(row["context"]["title"], row["context"]["sentences"])]


def assign_ids(pairs):
    """({(title, text): id}, [titles met with different texts]).

    The same Wikipedia paragraph comes with many questions, so ids come from
    the title alone and the copies merge. If one title comes with two
    different texts, merging would lose one of them, so every paragraph of
    that title gets an id from title + text instead.
    """
    texts_by_title = defaultdict(set)
    for title, text in pairs:
        texts_by_title[title].add(text)
    ids, conflicted = {}, []
    for title in sorted(texts_by_title):
        texts = texts_by_title[title]
        if len(texts) == 1:
            ids[(title, next(iter(texts)))] = title_id(title)
        else:
            conflicted.append(title)
            for text in sorted(texts):
                ids[(title, text)] = title_text_id(title, text)
    # 12 hex digits make a clash extremely unlikely, but one would silently merge two paragraphs.
    owner = {}
    for key, pid in ids.items():
        if owner.setdefault(pid, key) != key:
            raise ValueError(f"two different paragraphs got the id {pid}: {owner[pid][0]!r} and {key[0]!r}")
    return ids, conflicted


def gold_titles(row):
    """(the two gold titles in supporting-facts order, None), or (None, why the question can't be used)."""
    titles = list(dict.fromkeys(clean_title(title) for title in row["supporting_facts"]["title"]))
    if len(titles) != 2:
        return None, "not_two_gold_titles"
    context = {clean_title(title) for title in row["context"]["title"]}
    if any(title not in context for title in titles):
        return None, "gold_title_missing"
    return titles, None


# ---------------------------------------------------------------- sampling

def sample_questions(rows, n, rng):
    """Seeded stratified sample: n // 2 comparison questions and the rest bridge."""
    want = {"bridge": n - n // 2, "comparison": n // 2}
    picked = []
    for kind in ("bridge", "comparison"):
        pool = sorted((row for row in rows if row["type"] == kind), key=lambda row: row["row_idx"])
        if len(pool) < want[kind]:
            raise ValueError(f"only {len(pool)} {kind} questions, {want[kind]} asked for")
        picked.extend(rng.sample(pool, want[kind]))
    return picked


# ---------------------------------------------------------------- hop-2

def mentions(name, text):
    """True if `name` appears in `text` as whole words, ignoring case."""
    if not name:
        return False
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE) is not None


def base_title(title):
    """The title without a trailing "(...)": "Kiss and Tell (1945 film)" -> "Kiss and Tell"."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", title).strip()


def find_hop2(question, answer, titles, texts):
    """(index 0 or 1 of the hop-2 gold paragraph of a bridge question, the rule that decided).

    The hop-2 paragraph is about the middle entity, which the other gold
    paragraph names. Rules, in order, until exactly one paragraph qualifies:
    "answer_not_named" (only its text holds the answer, and the question does
    not name it, so a search has to find it first: "What summit is in the
    county whose seat is Helena?" ends at the summit's paragraph, although
    that paragraph names the county),
    "title_in_text" (its title appears in the other's text),
    "base_title_in_text" (the same without a "(...)" ending),
    "answer_in_text" (the answer is in its text: the last hop holds the answer),
    "not_in_question" (the middle entity is usually not named in the question),
    and finally "second_supporting_fact" (the later of the two in HotpotQA's
    supporting facts), so the choice is always the same.
    """
    (a, b), (text_a, text_b) = titles, texts
    answer_in = [mentions(answer, text_a), mentions(answer, text_b)]
    if answer_in[0] != answer_in[1]:
        last = 0 if answer_in[0] else 1
        if not mentions(base_title(titles[last]), question):
            return last, "answer_not_named"
    for rule, (name_a, name_b) in (("title_in_text", (a, b)),
                                   ("base_title_in_text", (base_title(a), base_title(b)))):
        a_in_b, b_in_a = mentions(name_a, text_b), mentions(name_b, text_a)
        if a_in_b != b_in_a:
            return (0 if a_in_b else 1), rule
    if answer_in[0] != answer_in[1]:
        return (0 if answer_in[0] else 1), "answer_in_text"
    a_in_q, b_in_q = mentions(base_title(a), question), mentions(base_title(b), question)
    if a_in_q != b_in_q:
        return (1 if a_in_q else 0), "not_in_question"
    return 1, "second_supporting_fact"


# ---------------------------------------------------------------- placement

def colour_gold_graph(edges, n_colours, rng):
    """Colour gold paragraphs so the two ends of every edge differ; return (colour, component, dropped).

    `edges` is [(question id, paragraph a, paragraph b)]. Breadth-first from
    each uncoloured paragraph (in sorted order), each newly reached paragraph
    gets a colour none of its coloured neighbours has (with two colours there
    is only one choice; with more, a seeded random one). An edge whose ends
    end up with the same colour is a question that cannot be placed: it goes
    in `dropped`. `component` maps each paragraph to the first paragraph of
    its connected group.
    """
    neighbours = defaultdict(list)
    for qid, a, b in edges:
        neighbours[a].append((b, qid))
        neighbours[b].append((a, qid))
    for pid in neighbours:
        neighbours[pid].sort()
    colour, component, dropped = {}, {}, set()

    def pick(pid):
        counts = Counter(colour[other] for other, qid in neighbours[pid] if other in colour and qid not in dropped)
        free = [c for c in range(n_colours) if c not in counts]
        if free:
            return rng.choice(free)
        return min(range(n_colours), key=lambda c: (counts[c], c))  # least conflict; the clash is dropped below

    for start in sorted(neighbours):
        if start in colour:
            continue
        colour[start], component[start] = 0, start
        queue = deque([start])
        while queue:
            pid = queue.popleft()
            for other, qid in neighbours[pid]:
                if qid in dropped:
                    continue
                if other not in colour:
                    colour[other], component[other] = pick(other), start
                    queue.append(other)
                if colour[other] == colour[pid]:
                    dropped.add(qid)
    return colour, component, dropped


def choose_ask_colours(components, colour, hop2_by_component, n_colours, rng):
    """{component: the colour that goes on the asking node}, balancing local and remote bridge questions.

    Swapping the colours of a whole connected group keeps every gold pair
    apart, so each group's orientation is free. A group decides the place of
    the hop-2 paragraphs of its bridge questions: with colour c on the asking
    node, those whose hop-2 paragraph has colour c are "local". Groups that
    can move the balance most go first; each then takes the choice that
    brings (local - remote) closest to zero; ties are broken at random.
    """
    entries = []
    for comp in sorted(components):
        counts = Counter(colour[pid] for pid in hop2_by_component.get(comp, []))
        local = [counts.get(c, 0) for c in range(n_colours)]
        entries.append((-(max(local) - min(local)), rng.random(), comp, local, sum(local)))
    entries.sort()
    balance, choice = 0, {}
    for _, _, comp, local, total in entries:
        _, _, best = min((abs(balance + 2 * count - total), rng.random(), c) for c, count in enumerate(local))
        choice[comp] = best
        balance += 2 * local[best] - total
    return choice


def colour_nodes(ask_colour, n_colours, ask_node, nodes, rng):
    """{colour: node}: `ask_colour` on the asking node, the other colours on the other nodes in random order."""
    others = [node for node in range(nodes) if node != ask_node]
    rng.shuffle(others)
    mapping = {ask_colour: ask_node}
    mapping.update(zip([c for c in range(n_colours) if c != ask_colour], others))
    return mapping


def interleave(*lists):
    """Take one item from each list in turn: interleave([1, 2, 3], ["a"]) -> [1, "a", 2, 3]."""
    return [item for group in itertools.zip_longest(*lists) for item in group if item is not None]


def build(rows, questions=200, background=1000, nodes=2, ask_node=0, seed=7):
    """Choose, place and describe everything; no files are touched. Returns a dict (see main)."""
    if nodes < 2:
        raise ValueError("--nodes must be at least 2: the two gold paragraphs go on different nodes")
    if not 0 <= ask_node < nodes:
        raise ValueError("--ask-node must be in [0, nodes)")
    rows = sorted(rows, key=lambda row: row["row_idx"])

    def rng(purpose):
        # One random generator per step, so changing one step never shifts another's choices.
        return random.Random(f"{seed}:{purpose}")

    asked = sample_questions(rows, questions, rng("sample"))
    asked_ids = {row["id"] for row in asked}
    rest = [row for row in rows if row["id"] not in asked_ids]
    if background > len(rest):
        raise ValueError(f"only {len(rest)} questions are left for the background, {background} asked for")
    extra = rng("background").sample(rest, background)

    pairs = [pair for row in asked + extra for pair in context_paragraphs(row)]
    ids, conflicted = assign_ids(pairs)
    paragraphs = {pid: {"id": pid, "title": title, "content": paragraph_content(title, text)}
                  for (title, text), pid in ids.items()}

    dropped = {}
    kept = []
    for row in asked:
        titles, reason = gold_titles(row)
        if reason:
            dropped[row["id"]] = reason
            continue
        context = {}
        for title, text in context_paragraphs(row):
            context.setdefault(title, text)  # a title repeated in one question: the first copy
        texts = [context[title] for title in titles]
        kept.append({"row": row, "titles": titles, "texts": texts,
                     "gold": [ids[(title, context[title])] for title in titles]})

    edges = sorted((q["row"]["id"], q["gold"][0], q["gold"][1]) for q in kept)
    colour, component, conflicts = colour_gold_graph(edges, nodes, rng("colour"))
    for qid in conflicts:
        dropped[qid] = "placement_conflict"
    kept = [q for q in kept if q["row"]["id"] not in conflicts]

    hop2_by_component = defaultdict(list)
    for q in kept:
        if q["row"]["type"] == "bridge":
            q["hop2"] = find_hop2(q["row"]["question"], q["row"]["answer"], q["titles"], q["texts"])
            pid = q["gold"][q["hop2"][0]]
            hop2_by_component[component[pid]].append(pid)
    components = sorted({component[pid] for q in kept for pid in q["gold"]})
    ask_colours = choose_ask_colours(components, colour, hop2_by_component, nodes, rng("orient"))
    node_rng = rng("nodes")
    mapping = {comp: colour_nodes(ask_colours[comp], nodes, ask_node, nodes, node_rng) for comp in components}

    node_of = {}
    for q in kept:
        for pid in q["gold"]:
            node_of[pid] = mapping[component[pid]][colour[pid]]
    gold_set = set(node_of)
    spread = rng("spread")
    for pid in sorted(paragraphs):
        if pid not in node_of:
            node_of[pid] = spread.randrange(nodes)
    asked_context = {ids[pair] for row in asked for pair in context_paragraphs(row)}
    for pid, paragraph in paragraphs.items():
        paragraph["node"] = node_of[pid]
        paragraph["role"] = "gold" if pid in gold_set else ("distractor" if pid in asked_context else "background")

    records = []
    for q in kept:
        row = q["row"]
        hop2_id = hop2_rule = location = None
        if "hop2" in q:
            hop2_id, hop2_rule = q["gold"][q["hop2"][0]], q["hop2"][1]
            location = "local" if node_of[hop2_id] == ask_node else "remote"
        records.append({
            "id": row["id"], "question": row["question"], "answer": row["answer"],
            "answer_type": answer_type(row["answer"]), "type": row["type"], "level": row.get("level"),
            "gold_titles": q["titles"], "gold_ids": q["gold"], "gold_nodes": [node_of[p] for p in q["gold"]],
            "hop2_id": hop2_id, "hop2_rule": hop2_rule, "gold_location": location,
        })
    order_rng = rng("order")
    groups = {key: [r for r in records if (r["type"], r["gold_location"]) == key]
              for key in (("bridge", "local"), ("bridge", "remote"), ("comparison", None))}
    for key in groups:
        order_rng.shuffle(groups[key])
    others = [r for r in records if (r["type"], r["gold_location"]) not in groups]
    ordered = interleave(interleave(groups[("bridge", "local")], groups[("bridge", "remote")]),
                         groups[("comparison", None)]) + others

    longest = max(paragraphs.values(), key=lambda p: (len(p["content"]), p["id"]))

    def length_summary(pids):
        # Passage length matters for the node's passage_chars / context_chars settings.
        lengths = sorted(len(paragraphs[pid]["content"]) for pid in pids)
        if not lengths:
            return None
        pick = lambda q: lengths[min(len(lengths) - 1, int(q * len(lengths)))]
        return {"median": pick(0.5), "p95": pick(0.95), "p99": pick(0.99), "max": lengths[-1]}

    stats = {
        "asked_sampled": len(asked),
        "asked_kept": len(ordered),
        "background_questions": len(extra),
        "by_type": dict(sorted(Counter(r["type"] for r in ordered).items())),
        "by_answer_type": dict(sorted(Counter(r["answer_type"] for r in ordered).items())),
        "gold_location": dict(sorted(Counter(r["gold_location"] for r in ordered
                                             if r["type"] == "bridge").items())),
        "hop2_rule": dict(sorted(Counter(r["hop2_rule"] for r in ordered if r["hop2_rule"]).items())),
        "dropped": {"total": len(dropped), "by_reason": dict(sorted(Counter(dropped.values()).items())),
                    "ids": dict(sorted(dropped.items()))},
        "paragraphs": {
            "total": len(paragraphs),
            "per_node": [sum(1 for p in paragraphs.values() if p["node"] == n) for n in range(nodes)],
            "gold_per_node": [sum(1 for p in gold_set if node_of[p] == n) for n in range(nodes)],
            "by_role": dict(sorted(Counter(p["role"] for p in paragraphs.values()).items())),
            "titles_with_different_texts": len(conflicted),
            "ids_from_title_and_text": sum(1 for (title, _), pid in ids.items() if pid != title_id(title)),
            "conflicted_titles": conflicted[:50],
        },
        "longest_paragraph": {"chars": len(longest["content"]), "id": longest["id"], "title": longest["title"]},
        "paragraph_chars": {"all": length_summary(paragraphs), "gold": length_summary(gold_set)},
    }
    return {"questions": ordered, "paragraphs": [paragraphs[pid] for pid in sorted(paragraphs)], "stats": stats}


# ---------------------------------------------------------------- output

def disk_usage(path):
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, name)) for name in files)
    return total


def git(*arguments):
    try:
        return subprocess.run(["git", *arguments], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    except OSError:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="datasets/agentic/hotpotqa", help="output folder (raw/ cache inside)")
    p.add_argument("--questions", type=int, default=200, help="asked questions, half bridge half comparison")
    p.add_argument("--background", type=int, default=1000, help="other questions whose paragraphs are added")
    p.add_argument("--nodes", type=int, default=2)
    p.add_argument("--ask-node", type=int, default=0, help="the node the questions are asked at")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--refetch", action="store_true", help="download the split again instead of using raw/")
    args = p.parse_args()

    rows, fetch, cached = load_or_fetch(os.path.join(args.out, "raw"), args.refetch)
    try:
        result = build(rows, args.questions, args.background, args.nodes, args.ask_node, args.seed)
    except ValueError as e:
        p.error(str(e))

    for node in range(args.nodes):
        write_jsonl(os.path.join(args.out, f"node{node}", CORPUS_FILE),
                    [{"id": para["id"], "title": para["title"], "content": para["content"]}
                     for para in result["paragraphs"] if para["node"] == node])
    stale = sorted(name for name in os.listdir(args.out)
                   if name.startswith("node") and name[4:].isdigit() and int(name[4:]) >= args.nodes)
    if stale:
        log(f"warning: {', '.join(stale)} in {args.out} are left from an earlier run with more nodes")
    write_jsonl(os.path.join(args.out, "questions.jsonl"), result["questions"])
    write_jsonl(os.path.join(args.out, "paragraphs.jsonl"),
                [{k: para[k] for k in ("id", "title", "node", "role")} for para in result["paragraphs"]])
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/agentic/prepare_hotpotqa.py",
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),  # uncommitted changes when the set was made
        "parameters": {"questions": args.questions, "background": args.background, "nodes": args.nodes,
                       "ask_node": args.ask_node, "seed": args.seed},
        "source": dict(fetch, from_cache=cached),
        "corpus_file": CORPUS_FILE,
        **result["stats"],
    }
    write_json(os.path.join(args.out, "manifest.json"), manifest)

    s = result["stats"]
    log(f"questions: {s['asked_kept']} kept of {s['asked_sampled']} sampled {s['by_type']}; "
        f"bridge gold_location {s['gold_location']}; dropped {s['dropped']['by_reason'] or 'none'}")
    log(f"paragraphs: {s['paragraphs']['total']} (per node {s['paragraphs']['per_node']}, "
        f"gold per node {s['paragraphs']['gold_per_node']}); "
        f"longest {s['longest_paragraph']['chars']} characters")
    log(f"wrote {args.out} ({disk_usage(args.out) / 1e6:.1f} MB including raw/)")


if __name__ == "__main__":
    main()
