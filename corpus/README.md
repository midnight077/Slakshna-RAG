# RAG test corpus

A small two-node corpus for trying out peer-to-peer RAG (see the top-level README).

| Folder | Theme | Documents |
| :-- | :-- | :-- |
| `node1/` | Indian space missions | Chandrayaan-3, Chandrayaan-2, Mars Orbiter Mission, Aditya-L1, Gaganyaan |
| `node2/` | Scientists, a national park, an ancient civilisation | Vikram Sarabhai, Satish Dhawan, A. P. J. Abdul Kalam, Homi J. Bhabha, Kaziranga National Park, Indus Valley Civilisation |
| `node1/arxiv_*.pdf` | Early RAG research papers | RAG (Lewis et al. 2020), Dense Passage Retrieval (Karpukhin et al. 2020), Fusion-in-Decoder (Izacard and Grave 2021) |
| `node2/arxiv_*.pdf` | Later RAG research papers | Self-RAG (Asai et al. 2023), Corrective RAG (Yan et al. 2024), Lost in the Middle (Liu et al. 2023) |

The research papers are not in git. Download them on every machine before starting a node:

```bash
python3 scripts/rag_fetch_papers.py
```

Each node gets only its own folder. The themes are different on purpose, so a question about a node 2 topic cannot be answered by node 1 alone.

## Files

- `node*/*.pdf` — one PDF per Wikipedia article, about 53,000 words in total; the six papers add about 57,000 words (node 1: 22,000, node 2: 35,000), including their reference lists.
- `manifest.json` — title, source URL, Wikipedia revision id and word count for every Wikipedia PDF.
- `questions.jsonl` — 19 test questions with reference answers and the PDFs that contain them:
  - `node1_only` (7): answerable from node 1's documents;
  - `node2_only` (7): answerable only from node 2's documents, so asking node 1 tests the peer request;
  - `cross_node` (5): need one passage from each node.

  q01–q15 are about the Wikipedia articles, q16–q19 about the research papers. The later papers cite the earlier ones, but the facts q16–q19 ask for appear only in the listed source files.

Some people in node 2's folder are mentioned by name in node 1's documents (for example the Satish Dhawan Space Centre), but the facts the questions ask for appear only in the listed source files.

## Source and licence

The Wikipedia PDFs hold the plain-text extract of English Wikipedia articles, fetched through the MediaWiki API on 2026-10-11, with reference and link sections removed. Wikipedia text is licensed CC BY-SA 4.0; each PDF's first page cites its source URL and revision.

The research papers are downloaded from arXiv by `scripts/rag_fetch_papers.py`, which lists each paper's arXiv id and version. Self-RAG is CC BY 4.0; the others are under arXiv's non-exclusive distribution licence, which does not allow us to redistribute them, so `.gitignore` excludes `corpus/node*/arxiv_*.pdf`.

## Rebuilding

```bash
uv run --no-project --with reportlab python scripts/rag_build_corpus.py corpus
```

This rebuilds only the Wikipedia PDFs and `manifest.json` (the papers are listed in `scripts/rag_fetch_papers.py` instead). It fetches the current revision of each article, so the text and `manifest.json` will differ from this snapshot and the answers in `questions.jsonl` should be rechecked.
