"""Embed every snippet of a prepared dataset once, for the global baseline,
the routing simulation and `rag_engine.py ingest --vectors`.

    .venv-rag/bin/python scripts/m9/embed_cache.py --data datasets/textbooks --threads 120
    .venv-rag/bin/python scripts/m9/embed_cache.py --data datasets/tapestry/legal_rag_bench \
        --corpus datasets/tapestry/legal_rag_bench/corpus/legal_rag_bench.jsonl \
        --model Qwen/Qwen3-Embedding-0.6B --block 256

Writes <data>/embeddings/<model>/ with vectors.npy (float32, unit rows, in
corpus.jsonl order), ids.json and meta.json; the format rag/vector_cache.py
reads. Work is saved in blocks under parts/, so an interrupted run resumes
where it stopped. Vectors are computed exactly as the sidecar's Embedder does
(same model, normalised), so the ingest spot check passes.

On a many-core machine several processes are faster than one with many
threads. `--shard I/N` makes a process compute only blocks I, I+N, I+2N, ...
and stop without assembling; start N of them (I = 0 .. N-1), each with its
own cores, e.g. `taskset -c 0-31 ... --shard 0/4 --threads 32`. When all have
finished, run the same command once without --shard: it finds every block
saved and only assembles vectors.npy.
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from m9_common import DEFAULT_MODEL, ROOT, log, model_slug, read_jsonl, write_json

sys.path.insert(0, ROOT)


def parse_shard(value):
    """"I/N" -> (I, N); None -> (0, 1), i.e. every block."""
    if not value:
        return 0, 1
    try:
        shard, shards = (int(x) for x in value.split("/"))
    except ValueError:
        raise SystemExit(f"--shard must look like 0/4, not {value!r}")
    if not 0 <= shard < shards:
        raise SystemExit(f"--shard {value}: I must be between 0 and N-1")
    return shard, shards


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder written by prepare_textbooks.py")
    p.add_argument("--corpus", help="snippet file to embed (default: <data>/corpus.jsonl)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch's default, all cores)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block", type=int, default=4096, help="snippets per saved block")
    p.add_argument("--shard", help="I/N: compute only blocks I, I+N, ... and do not assemble")
    args = p.parse_args()
    shard, shards = parse_shard(args.shard)

    if args.threads:
        os.environ["SLAKSHNA_TORCH_THREADS"] = str(args.threads)
    from rag.embedder import Embedder

    corpus = read_jsonl(args.corpus or os.path.join(args.data, "corpus.jsonl"))
    out = os.path.join(args.data, "embeddings", model_slug(args.model))
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)
    ids = [row["id"] for row in corpus]
    ids_path = os.path.join(parts, "ids.json")
    if os.path.exists(ids_path):
        with open(ids_path, encoding="utf-8") as f:
            if json.load(f) != ids:
                sys.exit(f"{parts} holds blocks for a different corpus; delete {out} and run again")
    else:
        # Through a file of its own, so shards started together don't mix their writes.
        tmp = f"{ids_path}.{os.getpid()}.part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(ids, f)
        os.replace(tmp, ids_path)

    log(f"loading {args.model}")
    embedder = Embedder(args.model)
    blocks = range(0, len(corpus), args.block)
    block_path = lambda number: os.path.join(parts, f"block_{number:05d}.npy")
    todo = [(number, start) for number, start in enumerate(blocks)
            if number % shards == shard and not os.path.exists(block_path(number))]
    left = sum(len(corpus[start:start + args.block]) for _, start in todo)
    log(f"{len(todo)} blocks to compute" + (f" (shard {shard}/{shards})" if args.shard else ""))
    started, done = time.time(), 0
    for position, (number, start) in enumerate(todo, start=1):
        path = block_path(number)
        texts = [row["content"] for row in corpus[start:start + args.block]]
        vectors = embedder.model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                                        show_progress_bar=False)
        np.save(path + ".tmp.npy", np.asarray(vectors, dtype=np.float32))
        os.replace(path + ".tmp.npy", path)
        done += len(texts)
        left -= len(texts)
        rate = done / (time.time() - started)
        log(f"block {number + 1}/{len(blocks)} ({position} of {len(todo)} in this run): "
            f"{rate:.1f} snippets/s, about {left / rate / 60:.0f} min left")

    if args.shard:
        saved = sum(os.path.exists(block_path(n)) for n in range(len(blocks)))
        log(f"shard {shard}/{shards} done; {saved} of {len(blocks)} blocks saved. When every shard "
            f"has finished, run the same command without --shard to assemble the vectors.")
        return
    missing = [n for n in range(len(blocks)) if not os.path.exists(block_path(n))]
    if missing:
        sys.exit(f"blocks {missing[:5]}... are missing; is another process still writing them?")

    vectors = np.concatenate([np.load(block_path(n)) for n in range(len(blocks))])
    assert vectors.shape == (len(corpus), embedder.dim)
    np.save(os.path.join(out, "vectors.npy"), vectors)
    write_json(os.path.join(out, "ids.json"), ids)
    write_json(os.path.join(out, "meta.json"), {"embedding_model": args.model, "dim": embedder.dim,
                                                "count": len(ids), "batch_size": args.batch_size})
    for path in glob.glob(os.path.join(parts, "*")):
        os.remove(path)
    os.rmdir(parts)
    log(f"wrote {vectors.shape[0]} vectors of {vectors.shape[1]} values to {out}")


if __name__ == "__main__":
    main()
