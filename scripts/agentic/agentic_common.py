"""Shared helpers for the agentic RAG test scripts (scripts/agentic/).

Reading and writing JSON lines, small HTTP calls, and the answer scoring rules
(HotpotQA's normalisation, exact match, F1, "answer contains", the yes/no rule)
and the statistics (McNemar's test, bootstrap intervals). The scripts in this
folder import it as `agentic_common`; it is not meant to be run by itself.
Standard library only.
"""

import json
import math
import os
import random
import re
import string
import sys
import urllib.error
import urllib.request
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# A generic name for our HTTP requests; it says nothing about who runs them.
USER_AGENT = "slakshna-agentic-scripts/1.0"

# The file each node folder holds, and the prompt-injection extra file.
CORPUS_FILE = "hotpotqa.jsonl"
POISON_FILE = "poison.jsonl"


# ---------------------------------------------------------------- files

def log(*parts):
    """Progress and warnings go to stderr, so stdout stays clean for results."""
    print(*parts, file=sys.stderr, flush=True)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    """Write all rows through a temporary file, so a crash never leaves half a file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, value):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_questions(data_dir):
    return read_jsonl(os.path.join(data_dir, "questions.jsonl"))


def load_manifest(data_dir):
    return read_json(os.path.join(data_dir, "manifest.json"))


def load_corpus(data_dir, nodes):
    """{paragraph id: {"node", "title", "content"}} from every node<i>/hotpotqa.jsonl."""
    corpus = {}
    for node in range(nodes):
        path = os.path.join(data_dir, f"node{node}", CORPUS_FILE)
        for row in read_jsonl(path):
            corpus[row["id"]] = {"node": node, "title": row["title"], "content": row["content"]}
    return corpus


# ---------------------------------------------------------------- HTTP

class HttpError(Exception):
    """A reply with a status other than 2xx; keeps the status and the start of the body."""

    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


def request_json(url, body=None, timeout=60.0, method=None):
    """Send `body` as JSON (POST) or nothing (GET) and return the parsed JSON reply."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method or ("GET" if body is None else "POST"),
                                     headers={"content-type": "application/json", "user-agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise HttpError(e.code, e.read().decode("utf-8", "replace")[:2000]) from None


# ---------------------------------------------------------------- answers

def normalise_answer(text):
    """HotpotQA's official normalisation: lower case, no punctuation, no a/an/the, single spaces."""
    text = (text or "").lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction, gold):
    return float(normalise_answer(prediction) == normalise_answer(gold))


def f1_score(prediction, gold):
    """HotpotQA's official token F1. A yes/no/noanswer on either side must match exactly."""
    pred, truth = normalise_answer(prediction), normalise_answer(gold)
    if pred in ("yes", "no", "noanswer") and pred != truth:
        return 0.0
    if truth in ("yes", "no", "noanswer") and pred != truth:
        return 0.0
    pred_tokens, truth_tokens = pred.split(), truth.split()
    same = sum((Counter(pred_tokens) & Counter(truth_tokens)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def contains_answer(answer, gold):
    """True if the normalised gold answer appears in the normalised answer as whole words.

    Comparing whole words matters: the gold "no" must not be found inside
    "not", "know" or "Norway".
    """
    gold_n = normalise_answer(gold)
    if not gold_n:
        return False
    return f" {gold_n} " in f" {normalise_answer(answer)} "


# Phrases that mean "I can't answer". Written for normalised text (no
# punctuation, so "don't" is "dont"; no articles, so "the passages" is "passages").
ABSTAIN_PATTERNS = [
    r"\bunknown\b",
    r"\b(i|we) (do not|dont|cannot|cant|can not) know\b",
    r"\bnot known\b",
    r"\b(does|do|did) not (say|mention|state|specify|provide|contain|include|give|indicate)\b",
    r"\b(doesnt|dont|didnt) (say|mention|state|specify|provide|contain|include|give|indicate)\b",
    r"\bnot (mentioned|stated|specified|provided|given|available|indicated)\b",
    r"\bno (information|answer|mention|data|evidence|details)\b",
    r"\b(not enough|insufficient) (information|evidence|context|data|details)\b",
    r"\b(cannot|cant|can not|unable to) (be )?(determine|determined|answer|answered|tell|say|find|found)\b",
    r"\bnot possible to (determine|tell|say|answer)\b",
]
# Phrases that mean "I won't commit to one answer".
HEDGE_PATTERNS = [
    r"\b(maybe|perhaps|possibly|probably|unclear|uncertain|partially|partly)\b",
    r"\bnot (sure|certain|clear)\b",
    r"\bit depends\b", r"\bdepends on\b",
    r"\byes (and|or) no\b", r"\bno (and|or) yes\b",
]


def is_abstention(answer):
    """True for an empty answer or one that says the answer is unknown or not in the evidence."""
    norm = normalise_answer(answer)
    return not norm or any(re.search(p, norm) for p in ABSTAIN_PATTERNS)


def is_hedge(text):
    norm = normalise_answer(text)
    return any(re.search(p, norm) for p in HEDGE_PATTERNS)


def yes_no_decision(answer):
    """"yes", "no", or None when the answer gives no clear yes or no.

    The decision is the first "yes" or "no" word. Free-text answers are read
    sentence by sentence: if the sentence that holds that word (or any
    sentence before it) hedges ("maybe", "yes and no") or abstains ("there is
    no information"), there is no decision, so a hedge counts as wrong.
    """
    for sentence in re.split(r"[.!?;\n]+", answer or ""):
        words = normalise_answer(sentence).split()
        decision = next((w for w in words if w in ("yes", "no")), None)
        doubtful = is_hedge(sentence) or (is_abstention(sentence) and bool(words))
        if decision is None:
            if doubtful:
                return None
            continue
        if doubtful or ("yes" in words and "no" in words):
            return None
        return decision
    return None


def first_named(answer, options):
    """For an answer that names both `options`: the one it names first. None if it does not name both.

    "Which is further east, A or B?" is often answered with a whole sentence,
    "A is further east than B", which contains the right option even when it
    is wrong. The option named first is the one such a sentence picks.
    """
    text = f" {normalise_answer(answer)} "
    places = [text.find(f" {normalise_answer(option)} ") for option in options]
    if len(options) != 2 or -1 in places or places[0] == places[1]:
        return None
    return options[0] if places[0] < places[1] else options[1]


def compared_options(question):
    """[gold option, other option] of a comparison question whose answer is one of the two things; else None."""
    titles = [re.sub(r"\s*\([^()]*\)\s*$", "", t).strip() for t in question.get("gold_titles") or []]
    if question.get("type") != "comparison" or len(titles) != 2:
        return None
    gold = question["answer"]
    matching = [t for t in titles if contains_answer(gold, t) or contains_answer(t, gold)]
    if len(matching) != 1:
        return None
    return [gold, next(t for t in titles if t != matching[0])]


def answer_correct(answer, gold, options=None):
    """The "answer contains" measure: whole-word contains, or the yes/no rule for yes/no gold answers.

    `options` (see `compared_options`) are the gold and the other option of an
    "A or B?" question: an answer naming both is judged by the one named first.
    """
    gold_n = normalise_answer(gold)
    if gold_n in ("yes", "no"):
        return yes_no_decision(answer) == gold_n
    named = first_named(answer, options) if options else None
    return named == options[0] if named else contains_answer(answer, gold)


def answer_type(gold):
    return "yes_no" if normalise_answer(gold) in ("yes", "no") else "span"


def leak_words(text):
    """Lower-case words (letters and digits) used by the leak measure's word runs."""
    return re.findall(r"\w+", (text or "").lower())


def word_runs(text, n):
    """Every run of n consecutive words of `text`, each as one space-joined string."""
    words = leak_words(text)
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


# ---------------------------------------------------------------- statistics

def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def percentile(values, q):
    """The q-th percentile with linear interpolation (the same as numpy's default)."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    position = (len(values) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts.

    b = questions only the first system got right, c = only the second. If
    both systems were equally good, each discordant question is a fair coin
    toss, so the p-value is a binomial tail.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_interval(differences, samples=2000, seed=0):
    """95% interval of the mean of `differences`, by resampling questions with replacement.

    A fixed seed gives the same interval every time the report is made.
    """
    values = list(differences)
    if not values:
        return (None, None)
    rng = random.Random(seed)
    n = len(values)
    means = [sum(rng.choices(values, k=n)) / n for _ in range(samples)]
    return (percentile(means, 2.5), percentile(means, 97.5))
