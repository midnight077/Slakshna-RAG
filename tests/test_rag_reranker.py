"""Qwen3 reranker helpers in rag/reranker.py, with a fake tokenizer (no model download)."""

import unittest

import numpy as np

from rag.reranker import (QWEN3_PREFIX, QWEN3_SUFFIX, Qwen3Reranker, Reranker, is_qwen3_reranker,
                          qwen3_pair_text, qwen3_token_ids, yes_minus_no)


class CharTokenizer:
    """One token per character, so token counts are easy to predict."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def decode(ids):
    return "".join(chr(i) for i in ids)


class Qwen3PromptTest(unittest.TestCase):
    def test_model_names_pick_the_right_class(self):
        self.assertTrue(is_qwen3_reranker("Qwen/Qwen3-Reranker-0.6B"))
        self.assertTrue(is_qwen3_reranker("qwen/qwen3-reranker-4b"))
        self.assertFalse(is_qwen3_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2"))
        self.assertFalse(is_qwen3_reranker("ncbi/MedCPT-Cross-Encoder"))
        # Both classes score through the same method the server calls.
        self.assertTrue(callable(Reranker.score) and callable(Qwen3Reranker.score))

    def test_prompt_is_prefix_pair_suffix(self):
        [ids] = qwen3_token_ids(CharTokenizer(), "Who?", ["Bob."], instruction="Find it")
        self.assertEqual(decode(ids), QWEN3_PREFIX + "<Instruct>: Find it\n<Query>: Who?\n<Document>: Bob." + QWEN3_SUFFIX)
        self.assertEqual(qwen3_pair_text("I", "Q", "D"), "<Instruct>: I\n<Query>: Q\n<Document>: D")

    def test_long_pairs_lose_the_end_of_the_text_but_keep_the_suffix(self):
        fixed = len(QWEN3_PREFIX) + len(QWEN3_SUFFIX)
        [ids] = qwen3_token_ids(CharTokenizer(), "Q", ["x" * 1000], instruction="I", max_length=fixed + 60)
        self.assertEqual(len(ids), fixed + 60)
        text = decode(ids)
        self.assertTrue(text.startswith(QWEN3_PREFIX))
        self.assertTrue(text.endswith("xxx" + QWEN3_SUFFIX))

    def test_one_prompt_per_text_in_order(self):
        prompts = [decode(ids) for ids in qwen3_token_ids(CharTokenizer(), "Q", ["first", "second"])]
        self.assertIn("first", prompts[0])
        self.assertIn("second", prompts[1])

    def test_too_small_max_length_is_refused(self):
        with self.assertRaises(ValueError):
            qwen3_token_ids(CharTokenizer(), "Q", ["D"], max_length=10)


class YesMinusNoTest(unittest.TestCase):
    def test_score_is_yes_logit_minus_no_logit(self):
        logits = np.array([[0.0, 2.0, 5.0], [1.0, 3.0, -1.0]])  # columns: other, no, yes
        self.assertEqual(yes_minus_no(logits, yes_id=2, no_id=1), [3.0, -4.0])

    def test_non_finite_scores_are_an_error(self):
        with self.assertRaises(ValueError):
            yes_minus_no(np.array([[0.0, np.nan, 1.0]]), yes_id=2, no_id=1)


if __name__ == "__main__":
    unittest.main()
