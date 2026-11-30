"""Download Legal RAG Bench and write it in the shape a Slakshna node reads.

    python3 scripts/tapestry/prepare_legal_rag_bench.py --out datasets/tapestry/legal_rag_bench

Legal RAG Bench (huggingface.co/datasets/isaacus/legal-rag-bench) is 4,876
passages of a Victorian court handbook and 100 questions; each question names
the one passage that answers it. Writes, under --out:

    raw/corpus.jsonl, raw/qa.jsonl     the downloads, kept so a re-run needs no network
    corpus/legal_rag_bench.jsonl       one passage per line, {"id", "content"}: the node's corpus_dir.
                                       The node stores each line as one chunk with this id.
    questions.jsonl                    {"qid", "question"}
    answers.jsonl                      {"qid", "passage_id"}
    stats.json                         counts, source revision, passages with identical text

A passage's content is its title, a blank line and its text; footnotes are
left out. Standard library only.
"""

import argparse
import json
import os
import sys
import urllib.request

REPO = "isaacus/legal-rag-bench"
# Fixed version of the dataset, so every run uses the same data.
REVISION = "db0b31dc6d195ce9916897e1ac5e4e6209736c8a"
EXPECTED_PASSAGES = 4876
EXPECTED_QUESTIONS = 100


def download(name, dest):
    if os.path.exists(dest):
        return
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
    print(f"Downloading {url}", file=sys.stderr)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, open(dest + ".partial", "wb") as f:
        f.write(response.read())
    os.replace(dest + ".partial", dest)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def passage_content(title, text):
    """Title, blank line, text; the title is not repeated when the text already starts with it."""
    title, text = (title or "").strip(), (text or "").strip()
    if not title or text.lstrip("# ").startswith(title):
        return text
    return f"{title}\n\n{text}"


def convert(corpus_rows, qa_rows):
    """Return (passages, questions, answers, stats) and stop on anything unexpected."""
    passages = [{"id": str(r["id"]), "content": passage_content(r.get("title"), r.get("text"))}
                for r in corpus_rows]
    ids = [p["id"] for p in passages]
    if len(set(ids)) != len(ids):
        raise ValueError("passage ids are not unique")
    if any(not p["content"] for p in passages):
        raise ValueError("a passage has no text")
    known = set(ids)

    questions, answers = [], []
    for r in qa_rows:
        qid, gold = r["id"], str(r["relevant_passage_id"])
        if gold not in known:
            raise ValueError(f"question {qid}: answer passage {gold} is not in the corpus")
        questions.append({"qid": qid, "question": r["question"]})
        answers.append({"qid": qid, "passage_id": gold})

    # The node keeps only one of several chunks with identical text, so an
    # answer passage with a twin could be returned under the twin's id.
    by_text = {}
    for p in passages:
        by_text.setdefault(p["content"], []).append(p["id"])
    twins = {pid for group in by_text.values() if len(group) > 1 for pid in group}
    stats = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "revision": REVISION,
        "passages": len(passages),
        "questions": len(questions),
        "passages_with_identical_text": len(twins),
        "answer_passages_with_identical_text": sorted({a["passage_id"] for a in answers} & twins),
    }
    return passages, questions, answers, stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    raw_corpus = os.path.join(args.out, "raw", "corpus.jsonl")
    raw_qa = os.path.join(args.out, "raw", "qa.jsonl")
    download("corpus.jsonl", raw_corpus)
    download("qa.jsonl", raw_qa)

    passages, questions, answers, stats = convert(read_jsonl(raw_corpus), read_jsonl(raw_qa))
    if (stats["passages"], stats["questions"]) != (EXPECTED_PASSAGES, EXPECTED_QUESTIONS):
        raise SystemExit(f"expected {EXPECTED_PASSAGES} passages and {EXPECTED_QUESTIONS} questions, "
                         f"got {stats['passages']} and {stats['questions']}")

    write_jsonl(os.path.join(args.out, "corpus", "legal_rag_bench.jsonl"), passages)
    write_jsonl(os.path.join(args.out, "questions.jsonl"), questions)
    write_jsonl(os.path.join(args.out, "answers.jsonl"), answers)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
