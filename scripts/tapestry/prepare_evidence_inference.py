"""Turn Monash's Evidence Inference three-site split into Slakshna's input.

    python3 scripts/tapestry/prepare_evidence_inference.py \
        --monash tapestry_monash/tapestry_monash_M1/data/two-site/evidence_inference \
        --out datasets/tapestry/evidence_inference

--monash is the output folder of Monash's builder
(`bash scripts/reranker/two_site/build.sh evidence_inference` in their
repository). It reads prepared/documents.json (every article as a list of
sentences), v2/<site>/documents.json (which articles each site holds) and
v2/<site>/test.json (each site's test questions). Writes, under --out:

    corpus/all/evidence_inference.jsonl         every passage, {"id", "content"}
    corpus/<site>/evidence_inference.jsonl      only that site's articles (site = monash, bharatgen, iitd)
    questions.jsonl                             {"qid", "question", "site"}: every usable test question
    questions_sample100.jsonl                   the fixed sample: 34 iitd, 33 monash, 33 bharatgen (seed 42)
    answers.jsonl                               {"qid", "passage_ids", "article", "site"}
    stats.json                                  counts, passage lengths, questions left out, duplicates

Passages: each article is cut into passages of at most 250 words along
sentence boundaries (sentences are added until the next would go over 250);
a sentence over 250 words is cut into pieces of 250 words first. Passages
do not overlap. Id: "<article>-<n>", n = 0, 1, 2, ... Whitespace runs become
one space. Every passage starts with the article's title and a blank line,
except the first, which already contains the "TITLE: ..." line.

Questions: Monash's own text, "Intervention: ...\\nComparator: ...\\nOutcome: ...".
A question is usable when its evidence lines up with at least one sentence
(non-empty "positive"); the others are left out and counted. Its gold
passages are those holding (part of) a gold sentence. Standard library only.
"""

import argparse
import json
import os
import random
import re

SITES = ["monash", "bharatgen", "iitd"]
MAX_WORDS = 250
SAMPLE_SIZES = {"iitd": 34, "monash": 33, "bharatgen": 33}
SAMPLE_SEED = 42
TITLE = re.compile(r"\s*TITLE:\s*(.*?)\s*(?:\n\s*\n|$)", re.S)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def article_title(sentences):
    """The title from the article's "TITLE:" line, or "" if it has none."""
    match = TITLE.match(sentences[0]["text"]) if sentences else None
    return " ".join(match.group(1).split()) if match else ""


def pieces(sentences, max_words):
    """(sentence index, text) for every sentence; longer ones are cut into max_words pieces."""
    for index, sentence in enumerate(sentences):
        words = sentence["text"].split()
        for start in range(0, len(words), max_words):
            yield index, " ".join(words[start:start + max_words])


def article_passages(docid, sentences, max_words=MAX_WORDS):
    """[(passage id, content, indices of the sentences in it)] for one article."""
    groups, words, current, held = [], 0, [], set()
    for index, text in pieces(sentences, max_words):
        n = len(text.split())
        if current and words + n > max_words:
            groups.append((current, held))
            words, current, held = 0, [], set()
        current.append(text)
        held.add(index)
        words += n
    if current:
        groups.append((current, held))

    title = article_title(sentences)
    passages = []
    for number, (texts, held) in enumerate(groups):
        text = " ".join(texts)
        content = text if not title or text.startswith("TITLE:") else f"{title}\n\n{text}"
        passages.append((f"{docid}-{number}", content, held))
    return passages


def draw_sample(questions, sizes=None, seed=SAMPLE_SEED):
    """A fixed random sample per site (sizes: {site: count}, default SAMPLE_SIZES),
    kept in the questions' own order."""
    sizes = sizes or SAMPLE_SIZES
    rng = random.Random(seed)
    chosen = set()
    for site in sorted(sizes):
        pool = [q["qid"] for q in questions if q["site"] == site]
        if len(pool) < sizes[site]:
            raise ValueError(f"site {site} has {len(pool)} usable questions, fewer than {sizes[site]}")
        chosen.update(rng.sample(pool, sizes[site]))
    return [q for q in questions if q["qid"] in chosen]


def percentile(values, share):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))] if ordered else 0


def convert(documents, site_articles, site_tests, max_words=MAX_WORDS):
    """Return (corpora, questions, answers, stats) and stop on anything unexpected.

    documents: {docid: [{"text", "start", "end"}, ...]} for every article.
    site_articles: {site: set of docids}. site_tests: {site: [test rows]}.
    """
    seen = set()
    for site in SITES:
        overlap = seen & site_articles[site]
        if overlap:
            raise ValueError(f"site {site} shares {len(overlap)} articles with another site")
        seen |= site_articles[site]
    if seen != set(documents):
        raise ValueError(f"the sites hold {len(seen)} articles, the prepared corpus {len(documents)}")

    by_article, sentence_passages, owner = {}, {}, {}
    for site in SITES:
        for docid in sorted(site_articles[site]):
            owner[docid] = site
    split_sentences = 0
    for docid in sorted(documents):
        sentences = documents[docid]
        split_sentences += sum(len(s["text"].split()) > max_words for s in sentences)
        passages = article_passages(docid, sentences, max_words)
        by_article[docid] = passages
        for pid, _, held in passages:
            for index in held:
                sentence_passages.setdefault((docid, index), []).append(pid)

    corpora = {"all": []}
    for site in SITES:
        corpora[site] = [{"id": pid, "content": content}
                         for docid in sorted(site_articles[site]) for pid, content, _ in by_article[docid]]
        corpora["all"] += corpora[site]

    questions, answers, left_out = [], [], {site: [] for site in SITES}
    for site in SITES:
        for row in site_tests[site]:
            qid, docid = str(row["id"]), str(row["docid"])
            if owner.get(docid) != site:
                raise ValueError(f"question {qid}: article {docid} is not held by site {site}")
            if not row["positive"]:
                left_out[site].append(qid)
                continue
            if max(row["positive"]) >= len(documents[docid]):
                raise ValueError(f"question {qid}: gold sentence beyond the end of article {docid}")
            gold = {pid for index in row["positive"] for pid in sentence_passages.get((docid, index), [])}
            if not gold:
                raise ValueError(f"question {qid}: its gold sentences are in no passage")
            order = [pid for pid, _, _ in by_article[docid]]
            questions.append({"qid": qid, "question": row["query"], "site": site})
            answers.append({"qid": qid, "passage_ids": [p for p in order if p in gold],
                            "article": docid, "site": site})
    if len({q["qid"] for q in questions}) != len(questions):
        raise ValueError("question ids are not unique")

    # The node keeps only one of several chunks with identical text, so a
    # gold passage with a twin could be returned under the twin's id.
    by_text = {}
    for p in corpora["all"]:
        by_text.setdefault(p["content"], []).append(p["id"])
    twins = {pid for group in by_text.values() if len(group) > 1 for pid in group}
    gold_ids = {pid for a in answers for pid in a["passage_ids"]}
    lengths = [len(p["content"].split()) for p in corpora["all"]]
    gold_counts = {}
    for a in answers:
        gold_counts[len(a["passage_ids"])] = gold_counts.get(len(a["passage_ids"]), 0) + 1

    stats = {
        "articles": len(documents),
        "articles_without_title": sum(not article_title(s) for s in documents.values()),
        "passages": len(corpora["all"]),
        "passage_words_p50_p90_max": [percentile(lengths, 0.5), percentile(lengths, 0.9), max(lengths, default=0)],
        "sentences_over_max_words_cut": split_sentences,
        "max_words": max_words,
        "usable_questions": len(questions),
        "gold_passages_per_question": dict(sorted(gold_counts.items())),
        "passages_with_identical_text": len(twins),
        "gold_passages_with_identical_text": sorted(gold_ids & twins),
        "sites": {site: {
            "articles": len(site_articles[site]),
            "passages": len(corpora[site]),
            "test_questions": len(site_tests[site]),
            "usable_questions": sum(q["site"] == site for q in questions),
            "left_out_without_gold": left_out[site],
        } for site in SITES},
    }
    return corpora, questions, answers, stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--monash", required=True, help="Monash's data/two-site/evidence_inference folder")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    documents = read_json(os.path.join(args.monash, "prepared", "documents.json"))
    site_articles, site_tests = {}, {}
    for site in SITES:
        site_documents = read_json(os.path.join(args.monash, "v2", site, "documents.json"))
        changed = [d for d, sentences in site_documents.items() if documents.get(d) != sentences]
        if changed:
            raise SystemExit(f"site {site}: {len(changed)} articles differ from prepared/documents.json")
        site_articles[site] = set(site_documents)
        site_tests[site] = read_json(os.path.join(args.monash, "v2", site, "test.json"))

    corpora, questions, answers, stats = convert(documents, site_articles, site_tests)
    sample = draw_sample(questions)
    stats["sample"] = {site: sum(q["site"] == site for q in sample) for site in SITES}

    for name, rows in corpora.items():
        write_jsonl(os.path.join(args.out, "corpus", name, "evidence_inference.jsonl"), rows)
    write_jsonl(os.path.join(args.out, "questions.jsonl"), questions)
    write_jsonl(os.path.join(args.out, "questions_sample100.jsonl"), sample)
    write_jsonl(os.path.join(args.out, "answers.jsonl"), answers)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
