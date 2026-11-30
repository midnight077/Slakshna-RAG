"""Turn text into unit-length vectors with a sentence-transformers model.

Passages and questions go through different methods: `embed` for passages,
`embed_queries` for questions. Most models (e.g. BAAI/bge-base-en-v1.5,
all-MiniLM-L6-v2) treat both the same. Some, such as Qwen/Qwen3-Embedding-0.6B,
were trained to see an instruction in front of a question but not in front of
a passage; they declare it as their "query" prompt, and `embed_queries` adds it.
"""

import os

import numpy as np

# Several sidecars may share one machine; each would otherwise use every core.
THREADS_ENV = "SLAKSHNA_TORCH_THREADS"

# Longest text, in tokens, a model reads; the end of a longer text is dropped.
# Models that allow less (bge-base: 512) keep their own limit.
MAX_SEQ_LENGTH = 8192


class Embedder:
    def __init__(self, model_name):
        import torch
        from sentence_transformers import SentenceTransformer

        if os.environ.get(THREADS_ENV):
            torch.set_num_threads(int(os.environ[THREADS_ENV]))
        self.model_name = model_name
        # Always 32-bit floats. Some models (e.g. Qwen3-Embedding) are stored as
        # bfloat16, and recent transformers versions load them that way; CPUs
        # without bfloat16 instructions then run many times slower.
        self.model = SentenceTransformer(model_name, device="cpu",
                                         model_kwargs={"torch_dtype": torch.float32})
        if not self.model.max_seq_length or self.model.max_seq_length > MAX_SEQ_LENGTH:
            self.model.max_seq_length = MAX_SEQ_LENGTH
        prompts = getattr(self.model, "prompts", None) or {}
        self.query_prompt_name = "query" if prompts.get("query") else None
        self.dim = self.embed(["dimension probe"]).shape[1]

    def embed(self, texts):
        """Passages: a float32 array of shape (len(texts), dim) with unit-length rows."""
        return self._encode(texts, None)

    def embed_queries(self, texts):
        """Questions: like `embed`, with the model's query instruction if it has one."""
        return self._encode(texts, self.query_prompt_name)

    def _encode(self, texts, prompt_name):
        options = {"prompt_name": prompt_name} if prompt_name else {}
        vectors = self.model.encode(
            list(texts),
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            **options,
        )
        return np.asarray(vectors, dtype=np.float32)
