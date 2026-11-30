"""The Tapestry test scripts: data conversion and scoring (scripts/tapestry/)."""

import importlib.util
import os
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load_script(name):
    path = os.path.join(ROOT, "scripts", "tapestry", name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_script("prepare_legal_rag_bench")
score = load_script("score")


class PrepareTest(unittest.TestCase):
    def test_title_is_added_once(self):
        self.assertEqual(prepare.passage_content("1.2 Jurors", "Some text."), "1.2 Jurors\n\nSome text.")
        self.assertEqual(prepare.passage_content("1.1 Intro", "# 1.1 Intro\n\nText."), "# 1.1 Intro\n\nText.")
        self.assertEqual(prepare.passage_content("", "Text."), "Text.")

    def test_convert_keeps_ids_and_answers(self):
        corpus = [{"id": "a", "title": "A", "text": "alpha"}, {"id": "b", "title": "B", "text": "beta"}]
        qa = [{"id": 1, "question": "Which is beta?", "relevant_passage_id": "b"}]
        passages, questions, answers, stats = prepare.convert(corpus, qa)
        self.assertEqual(passages, [{"id": "a", "content": "A\n\nalpha"}, {"id": "b", "content": "B\n\nbeta"}])
        self.assertEqual(questions, [{"qid": 1, "question": "Which is beta?"}])
        self.assertEqual(answers, [{"qid": 1, "passage_id": "b"}])
        self.assertEqual(stats["passages_with_identical_text"], 0)

    def test_unknown_answer_passage_is_an_error(self):
        with self.assertRaises(ValueError):
            prepare.convert([{"id": "a", "title": "", "text": "x"}],
                            [{"id": 1, "question": "q", "relevant_passage_id": "zzz"}])

    def test_identical_texts_are_reported(self):
        corpus = [{"id": "a", "title": "", "text": "same"}, {"id": "b", "title": "", "text": "same"}]
        qa = [{"id": 1, "question": "q", "relevant_passage_id": "a"}]
        stats = prepare.convert(corpus, qa)[3]
        self.assertEqual(stats["passages_with_identical_text"], 2)
        self.assertEqual(stats["answer_passages_with_identical_text"], ["a"])


class ScoreTest(unittest.TestCase):
    def test_gold_rank(self):
        self.assertEqual(score.gold_rank(["x", "g", "y"], "g"), 2)
        self.assertIsNone(score.gold_rank(["x", "y"], "g"))
        self.assertEqual(score.gold_rank(["x"] * 10 + ["g"], "g"), 11)
        self.assertIsNone(score.gold_rank(["x"] * 20 + ["g"], "g"))  # 21st place is beyond the cutoff

    def test_metrics_by_hand(self):
        # Ranks 1, 2, 6, 15 and not found: Hit@1 = 1/5, Hit@5 = 2/5, Hit@10 = 3/5,
        # Hit@20 = 4/5, MRR@10 = (1 + 1/2 + 1/6 + 0 + 0) / 5 (rank 15 is past 10).
        m = score.metrics({1: 1, 2: 2, 3: 6, 4: 15, 5: None})
        self.assertEqual((m["hit@1"], m["hit@5"], m["hit@10"], m["hit@20"]), (0.2, 0.4, 0.6, 0.8))
        self.assertAlmostEqual(m["mrr@10"], (1 + 1 / 2 + 1 / 6) / 5)

    def test_failed_and_missing_questions_count_as_not_found(self):
        answers = {1: "g", 2: "h", 3: "i"}
        rows = [{"qid": 1, "passage_ids": ["g"]}, {"qid": 2, "error": "timeout"}]
        self.assertEqual(score.ranks(rows, answers), {1: 1, 2: None, 3: None})

    def test_compare_counts_better_worse_same(self):
        first = {1: 3, 2: 1, 3: None, 4: 2}
        second = {1: 1, 2: 2, 3: None, 4: 2}
        self.assertEqual(score.compare(first, second), (1, 1, 2))


if __name__ == "__main__":
    unittest.main()
