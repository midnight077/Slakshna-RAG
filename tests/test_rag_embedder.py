"""rag/embedder.py: questions get the model's query prompt, passages never do (no model download)."""

import unittest
from unittest import mock

import numpy as np

from rag.embedder import MAX_SEQ_LENGTH, Embedder


def fake_model_class(prompts, max_seq_length):
    """A stand-in for SentenceTransformer that records how `encode` was called."""

    class FakeModel:
        calls = []
        load_options = {}

        def __init__(self, name, device=None, **options):
            FakeModel.load_options = options
            self.prompts = prompts
            self.max_seq_length = max_seq_length

        def encode(self, texts, **options):
            FakeModel.calls.append(options.get("prompt_name"))
            return np.ones((len(texts), 3), dtype=np.float32) / np.sqrt(3)

    return FakeModel


def make_embedder(prompts, max_seq_length=512):
    model_class = fake_model_class(prompts, max_seq_length)
    with mock.patch("sentence_transformers.SentenceTransformer", model_class):
        embedder = Embedder("some/model")
    model_class.calls.clear()
    return embedder, model_class.calls


class EmbedderTest(unittest.TestCase):
    def test_a_model_with_a_query_prompt_uses_it_for_questions_only(self):
        embedder, calls = make_embedder({"query": "Instruct: find passages\nQuery:", "document": ""})
        embedder.embed(["a passage"])
        embedder.embed_queries(["a question"])
        self.assertEqual(calls, [None, "query"])

    def test_a_model_without_prompts_treats_questions_like_passages(self):
        embedder, calls = make_embedder({})
        embedder.embed(["a passage"])
        embedder.embed_queries(["a question"])
        self.assertEqual(calls, [None, None])

    def test_very_long_limits_are_capped_and_short_ones_kept(self):
        self.assertEqual(make_embedder({}, max_seq_length=131072)[0].model.max_seq_length, MAX_SEQ_LENGTH)
        self.assertEqual(make_embedder({}, max_seq_length=512)[0].model.max_seq_length, 512)
        self.assertEqual(make_embedder({}, max_seq_length=None)[0].model.max_seq_length, MAX_SEQ_LENGTH)

    def test_models_are_loaded_as_32_bit_floats(self):
        import torch

        model_class = fake_model_class({}, 512)
        with mock.patch("sentence_transformers.SentenceTransformer", model_class):
            Embedder("some/model")
        self.assertEqual(model_class.load_options["model_kwargs"]["torch_dtype"], torch.float32)

    def test_vectors_and_dimension(self):
        embedder, _ = make_embedder({})
        self.assertEqual(embedder.dim, 3)
        self.assertEqual(embedder.embed_queries(["q"]).shape, (1, 3))


if __name__ == "__main__":
    unittest.main()
