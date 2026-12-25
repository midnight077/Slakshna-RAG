"""How much do results change when nothing but the order of the questions changes?

    .venv-rag/bin/python scripts/agentic/repeat_noise.py --data datasets/agentic/hotpotqa \
        results/agentic/main/agent__two_round.jsonl results/agentic/repeat/agent__two_round.jsonl

Temperature 0 and a fixed seed do not make Ollama fully repeatable: when it
reuses the prompt it read before, a close call can go the other way. So the
same question can get another plan, and then other evidence and another
answer, depending on what was asked before it. Asking in the same order hides
this, so make the second file with `run_eval.py --reverse`. A difference
between two kinds of run only means something if it is clearly larger than
what this script reports. Standard library only.
"""

import argparse

from agentic_common import compared_options, load_questions, read_jsonl
from score import answer_text, answer_values, given_passages, has_response, retrieval_values


def answered(path):
    """id -> the last saved line with a response."""
    return {row["id"]: row for row in read_jsonl(path) if has_response(row)}


def compare(first, second, questions):
    """Counts of what differs between two repeats, over the questions both answered."""
    ids = [q for q in questions if q in first and q in second]
    out = {"questions": len(ids), "answer text": 0, "right/wrong": 0, "passages": 0, "both gold @8": 0}
    for i in ids:
        a, b, question = first[i], second[i], questions[i]
        out["answer text"] += answer_text(a) != answer_text(b)
        options = compared_options(question)
        out["right/wrong"] += (answer_values(a, question["answer"], options)["correct"]
                               != answer_values(b, question["answer"], options)["correct"])
        out["passages"] += set(given_passages(a) or []) != set(given_passages(b) or [])
        if given_passages(a) is not None:
            out["both gold @8"] += (retrieval_values(a, question["gold_ids"])["both@8"]
                                    != retrieval_values(b, question["gold_ids"])["both@8"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder written by prepare_hotpotqa.py")
    p.add_argument("first", help="result file of one run")
    p.add_argument("second", help="result file of the same run, asked in another order")
    args = p.parse_args()
    questions = {q["id"]: q for q in load_questions(args.data)}
    result = compare(answered(args.first), answered(args.second), questions)
    n = result.pop("questions")
    print(f"{n} questions answered in both files. Questions where this differs:")
    for name, count in result.items():
        print(f"  {name:14s} {count:4d}  ({100 * count / n if n else 0:.0f} %)")


if __name__ == "__main__":
    main()
