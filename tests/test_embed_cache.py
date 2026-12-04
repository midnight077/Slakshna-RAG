"""scripts/m9/embed_cache.py: blocks, resuming, and --shard (with a fake embedder, no model)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "m9"))
import embed_cache  # noqa: E402


class FakeModel:
    """Embeds a text as the unit vector of (its length, its first letter's code)."""
    calls = []

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
        FakeModel.calls.append(list(texts))
        rows = np.array([[len(t), ord(t[0])] for t in texts], dtype=np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class FakeEmbedder:
    dim = 2

    def __init__(self, model_name):
        self.model = FakeModel()


class EmbedCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = self.tmp.name
        self.texts = ["alpha", "bb", "ccc", "delta", "e", "ff", "ggggg"]
        with open(os.path.join(self.data, "corpus.jsonl"), "w") as f:
            for n, text in enumerate(self.texts):
                f.write(json.dumps({"id": f"p{n}", "content": text}) + "\n")
        fake = types.ModuleType("rag.embedder")
        fake.Embedder = FakeEmbedder
        patcher = mock.patch.dict(sys.modules, {"rag.embedder": fake})
        patcher.start()
        self.addCleanup(patcher.stop)
        FakeModel.calls = []
        self.out = os.path.join(self.data, "embeddings", "fake__model")

    def run_script(self, *extra):
        argv = ["embed_cache.py", "--data", self.data, "--model", "fake/model", "--block", "2", *extra]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()) as err:
            embed_cache.main()
        return err.getvalue()

    def expected(self):
        return FakeModel().encode(self.texts, 1, True, False)

    def test_one_run_writes_the_cache_in_corpus_order(self):
        self.run_script()
        np.testing.assert_array_equal(np.load(os.path.join(self.out, "vectors.npy")), self.expected())
        with open(os.path.join(self.out, "ids.json")) as f:
            self.assertEqual(json.load(f), [f"p{n}" for n in range(7)])
        self.assertFalse(os.path.exists(os.path.join(self.out, "parts")))

    def test_shards_split_the_blocks_and_a_plain_run_assembles(self):
        message = self.run_script("--shard", "0/2")
        self.assertIn("shard 0/2 done; 2 of 4 blocks saved", message)
        self.assertEqual(FakeModel.calls, [["alpha", "bb"], ["e", "ff"]])        # blocks 0 and 2
        self.assertFalse(os.path.exists(os.path.join(self.out, "vectors.npy")))  # shards don't assemble

        self.run_script("--shard", "1/2")
        self.assertEqual(FakeModel.calls[2:], [["ccc", "delta"], ["ggggg"]])     # blocks 1 and 3

        self.run_script()                                                         # finds all, embeds nothing
        self.assertEqual(len(FakeModel.calls), 4)
        np.testing.assert_array_equal(np.load(os.path.join(self.out, "vectors.npy")), self.expected())

    def test_a_shard_skips_blocks_already_saved(self):
        self.run_script("--shard", "0/2")
        self.run_script("--shard", "0/2")
        self.assertEqual(len(FakeModel.calls), 2)

    def test_bad_shard_values_are_refused(self):
        for value in ["2/2", "x", "1-4", "-1/3"]:
            with self.assertRaises(SystemExit):
                embed_cache.parse_shard(value)
        self.assertEqual(embed_cache.parse_shard(None), (0, 1))
        self.assertEqual(embed_cache.parse_shard("3/4"), (3, 4))


if __name__ == "__main__":
    unittest.main()
