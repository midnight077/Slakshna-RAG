"""Score (question, chunk) pairs with a cross-encoder, for reranking.

The embedder turns the question and each chunk into separate vectors and
compares them. A cross-encoder instead reads the question and one chunk
together and returns a single relevance score. That is slower (one model run
per chunk, at query time) but more accurate, so the node uses it only on the
few dozen best candidates, just before choosing the chunks the LLM sees.
"""

import os

import numpy as np

from .embedder import THREADS_ENV

# Question plus chunk, in tokens. Longer pairs are cut at the end.
MAX_LENGTH = 512
BATCH_SIZE = 16


class Reranker:
    def __init__(self, model_name):
        import torch
        from sentence_transformers import CrossEncoder

        if os.environ.get(THREADS_ENV):
            torch.set_num_threads(int(os.environ[THREADS_ENV]))
        self.model_name = model_name
        self.model = CrossEncoder(model_name, device="cpu", max_length=MAX_LENGTH)

    def score(self, query, texts):
        """One relevance score per text, in the same order; higher is more relevant."""
        if not texts:
            return []
        scores = self.model.predict(
            [(query, text) for text in texts],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )
        return [float(s) for s in np.asarray(scores, dtype=np.float64).reshape(-1)]
