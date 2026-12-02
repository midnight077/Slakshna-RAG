"""Qwen3 reranker helpers in rag/reranker.py, with a fake tokenizer and a tiny
random model (no model download)."""

import importlib.util
import os
import tempfile
import unittest

import numpy as np

from rag.reranker import (QWEN3_PREFIX, QWEN3_SUFFIX, Qwen3Reranker, Reranker, is_qwen3_reranker,
                          make_reranker, merge_lora_adapter, qwen3_pair_text, qwen3_split_token_ids,
                          qwen3_token_ids,
                          reranker_label, yes_minus_no)

HAVE_PEFT = importlib.util.find_spec("peft") is not None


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


class MarkingTokenizer:
    """One token per character, plus a 0 at the start of every `encode` call,
    so the ids show where the text was split into separately encoded pieces."""

    def encode(self, text, add_special_tokens=False):
        return [0] + [ord(c) for c in text]


def pieces(ids):
    """The separately encoded pieces of `ids` from `MarkingTokenizer`, as text."""
    out = []
    for i in ids:
        if i == 0:
            out.append("")
        else:
            out[-1] += chr(i)
    return out


class Qwen3SplitPromptTest(unittest.TestCase):
    def test_each_piece_is_encoded_on_its_own(self):
        [ids] = qwen3_split_token_ids(MarkingTokenizer(), "Who?", ["Bob."], instruction="Find it")
        self.assertEqual(pieces(ids), [QWEN3_PREFIX, "<Instruct>: Find it\n<Query>: ", "Who?",
                                       "\n<Document>: ", "Bob.", QWEN3_SUFFIX])

    def test_same_text_as_the_joined_prompt(self):
        [split] = qwen3_split_token_ids(CharTokenizer(), "Who?", ["Bob."], instruction="Find it")
        [joined] = qwen3_token_ids(CharTokenizer(), "Who?", ["Bob."], instruction="Find it")
        self.assertEqual(split, joined)  # with one token per character the layouts agree

    def test_long_query_is_cut_to_half_and_the_text_gets_the_rest(self):
        ids = qwen3_split_token_ids(CharTokenizer(), "q" * 1000, ["d" * 1000, "short"], instruction="I",
                                    max_length=800)
        long_text, short_text = (decode(i) for i in ids)
        self.assertIn(": " + "q" * 400 + "\n<Document>", long_text)  # half of max_length
        self.assertEqual(len(ids[0]), 800)
        self.assertTrue(long_text.endswith("d" + QWEN3_SUFFIX))
        self.assertIn("short" + QWEN3_SUFFIX, short_text)

    def test_too_small_max_length_is_refused(self):
        with self.assertRaises(ValueError):
            qwen3_split_token_ids(CharTokenizer(), "Q", ["D"], max_length=10)


class YesMinusNoTest(unittest.TestCase):
    def test_score_is_yes_logit_minus_no_logit(self):
        logits = np.array([[0.0, 2.0, 5.0], [1.0, 3.0, -1.0]])  # columns: other, no, yes
        self.assertEqual(yes_minus_no(logits, yes_id=2, no_id=1), [3.0, -4.0])

    def test_non_finite_scores_are_an_error(self):
        with self.assertRaises(ValueError):
            yes_minus_no(np.array([[0.0, np.nan, 1.0]]), yes_id=2, no_id=1)


class AdapterOptionsTest(unittest.TestCase):
    def test_label_names_the_adapter_when_there_is_one(self):
        self.assertEqual(reranker_label("Qwen/Qwen3-Reranker-0.6B"), "Qwen/Qwen3-Reranker-0.6B")
        self.assertEqual(reranker_label("Qwen/Qwen3-Reranker-0.6B", ""), "Qwen/Qwen3-Reranker-0.6B")
        self.assertEqual(reranker_label("Qwen/Qwen3-Reranker-0.6B", "adapters/L0"),
                         "Qwen/Qwen3-Reranker-0.6B + adapters/L0")

    def test_other_cross_encoders_refuse_an_adapter_or_instruction_before_loading(self):
        # Refused before any model is loaded, so this downloads nothing.
        with self.assertRaises(ValueError):
            make_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2", adapter="adapters/L0")
        with self.assertRaises(ValueError):
            make_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2", instruction="Find the rule")


def tiny_qwen3(seed=0):
    """A 2-layer Qwen3 chat model with random weights, small enough to build in a test."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    return Qwen3ForCausalLM(config).float().eval()


def save_tiny_adapter(folder, trained=True):
    """Save a LoRA adapter for `tiny_qwen3()` on q_proj and v_proj; `trained=False` leaves it a no-op."""
    import torch
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(tiny_qwen3(), LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                                                     task_type="CAUSAL_LM"))
    if trained:  # LoRA starts with lora_B = 0 (no change); training would move it
        torch.manual_seed(1)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.copy_(torch.randn_like(p) * 0.5)
    model.save_pretrained(folder)
    return model.eval()


@unittest.skipUnless(HAVE_PEFT, "peft is not installed")
class MergeLoraAdapterTest(unittest.TestCase):
    def test_merged_model_scores_like_base_plus_adapter(self):
        import torch

        ids = torch.tensor([[3, 9, 27, 5, 11]])
        with tempfile.TemporaryDirectory() as folder:
            with_adapter = save_tiny_adapter(folder)
            merged = merge_lora_adapter(tiny_qwen3(), folder)
        base = tiny_qwen3()
        with torch.no_grad():
            want = with_adapter(input_ids=ids).logits
            got = merged(input_ids=ids).logits
            plain = base(input_ids=ids).logits
        self.assertEqual(type(merged).__name__, "Qwen3ForCausalLM")  # merged back into a plain model
        self.assertEqual(next(merged.parameters()).dtype, torch.float32)
        self.assertTrue(torch.allclose(got, want, atol=1e-5))
        self.assertFalse(torch.allclose(got, plain, atol=1e-3))  # the adapter really changed something

    def test_adapter_that_changes_nothing_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            save_tiny_adapter(folder, trained=False)
            with self.assertRaises(ValueError):
                merge_lora_adapter(tiny_qwen3(), folder)

    def test_missing_adapter_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                merge_lora_adapter(tiny_qwen3(), os.path.join(folder, "no-such-adapter"))


if __name__ == "__main__":
    unittest.main()
