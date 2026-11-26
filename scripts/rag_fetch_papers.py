"""Download the RAG research papers of the two-node test corpus from arXiv.

Each paper goes into its node's folder as corpus/<node>/arxiv_<name>.pdf.
Most of these papers are under arXiv's non-exclusive licence, which lets
arXiv distribute them but not us, so the PDFs are git-ignored and every
machine runs this script instead:

    python3 scripts/rag_fetch_papers.py            # skips files already present
    python3 scripts/rag_fetch_papers.py --force    # download again

Uses only the Python standard library.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = "SlakshnaRAGCorpus/0.1 (academic research test corpus)"

# (node, file name, arXiv id with version, title)
PAPERS = [
    ("node1", "arxiv_rag_lewis2020.pdf", "2005.11401v4",
     "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"),
    ("node1", "arxiv_dpr_karpukhin2020.pdf", "2004.04906v3",
     "Dense Passage Retrieval for Open-Domain Question Answering"),
    ("node1", "arxiv_fid_izacard2021.pdf", "2007.01282v2",
     "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering"),
    ("node2", "arxiv_self_rag_asai2023.pdf", "2310.11511v1",
     "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"),
    ("node2", "arxiv_crag_yan2024.pdf", "2401.15884v3",
     "Corrective Retrieval Augmented Generation"),
    ("node2", "arxiv_lost_in_the_middle_liu2023.pdf", "2307.03172v3",
     "Lost in the Middle: How Language Models Use Long Contexts"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=str(ROOT / "corpus"))
    parser.add_argument("--force", action="store_true", help="download files that already exist")
    args = parser.parse_args()

    for node, name, arxiv_id, title in PAPERS:
        path = Path(args.corpus) / node / name
        if path.exists() and not args.force:
            print(f"have  {path}")
            continue
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()
        if not data.startswith(b"%PDF"):
            sys.exit(f"{url} did not return a PDF")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"got   {path} ({len(data) // 1024} KiB) {title}")


if __name__ == "__main__":
    main()
