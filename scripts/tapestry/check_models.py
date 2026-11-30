"""Download the embedder and the reranker, and try the reranker on one question.

    .venv-rag/bin/python scripts/tapestry/check_models.py

Run this once before starting the node: the node gives its sidecar only a few
minutes to start, which is not enough to download the models as well. It
prints how long each model took to load, the reranker's scores for one
question against a right and a wrong passage (the right one should score
higher), and the time per passage.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

QUESTION = ("Bob and Ted are close friends. Ted is on trial for drug offences, and Bob has been "
            "selected as a juror in Ted's case. Is the judge required to excuse Bob from serving on the jury?")
RIGHT = ("A judge should tell the jury panel that anyone who knows the accused, a witness or anyone "
         "involved in the trial may ask to be excused. The court may excuse a person if satisfied that "
         "the person will not be able to consider the case impartially.")
WRONG = ("Judges should warn the jury of the dangers of conducting experiments in the jury room, "
         "because the present condition of an object may not be its condition at the relevant time.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embedding-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--reranker-model", default="Qwen/Qwen3-Reranker-0.6B")
    args = p.parse_args()

    import transformers

    from rag.embedder import Embedder
    from rag.reranker import make_reranker

    print(f"transformers {transformers.__version__}")

    started = time.time()
    Embedder(args.embedding_model)
    print(f"embedder {args.embedding_model}: loaded in {time.time() - started:.0f} s")

    started = time.time()
    reranker = make_reranker(args.reranker_model)
    print(f"reranker {args.reranker_model} ({type(reranker).__name__}): loaded in {time.time() - started:.0f} s")

    texts = [RIGHT, WRONG] * 10  # 20 passages, like one query
    started = time.time()
    scores = reranker.score(QUESTION, texts)
    seconds = time.time() - started
    print(f"score for the right passage: {scores[0]:+.3f}")
    print(f"score for the wrong passage: {scores[1]:+.3f}")
    print(f"20 passages scored in {seconds:.1f} s ({seconds / 20:.2f} s per passage)")
    print("OK: the right passage scores higher" if scores[0] > scores[1]
          else "PROBLEM: the wrong passage scores higher")


if __name__ == "__main__":
    main()
