"""The Tapestry test scripts: data conversion and scoring (scripts/tapestry/)."""

import contextlib
import http.server
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load_script(name):
    path = os.path.join(ROOT, "scripts", "tapestry", name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_script("prepare_legal_rag_bench")
score = load_script("score")
ask_questions = load_script("ask_questions")
prepare_ei = load_script("prepare_evidence_inference")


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

    def test_several_gold_passages_any_one_counts(self):
        self.assertEqual(score.gold_rank(["x", "g2", "g1"], {"g1", "g2"}), 2)
        self.assertEqual(score.gold_rank(["x", "g1"], ["g1"]), 2)
        self.assertIsNone(score.gold_rank(["x", "y"], {"g1", "g2"}))

    def test_article_rank_uses_the_id_prefix(self):
        self.assertEqual(score.article_of("12345-3"), "12345")
        self.assertEqual(score.article_of("1.2-c2-s2"), "1.2-c2")
        rows = [{"qid": "a", "passage_ids": ["9-0", "7-4", "7-0"]}]
        self.assertEqual(score.ranks(rows, {"a": "7"}, key=score.article_of), {"a": 2})

    def test_read_answers_old_and_new_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = os.path.join(tmp, "old.jsonl"), os.path.join(tmp, "new.jsonl")
            with open(old, "w") as f:
                f.write(json.dumps({"qid": 1, "passage_id": "g"}) + "\n")
            with open(new, "w") as f:
                f.write(json.dumps({"qid": "q", "passage_ids": ["7-1", "7-2"], "article": "7", "site": "iitd"}) + "\n")
            self.assertEqual(score.read_answers(old), ({1: ["g"]}, None, None))
            self.assertEqual(score.read_answers(new), ({"q": ["7-1", "7-2"]}, {"q": "7"}, {"q": "iitd"}))

    def test_checks_count_peer_problems_rerank_failures_and_peer_passages(self):
        rows = [
            {"qid": 1, "flags": ["rerank_failed"], "verification": ["local", "verified"],
             "peers": [{"status": "ok", "flags": []}], "context_flags": [[], []], "timings_ms": {"peer_retrieve": 2000}},
            {"qid": 2, "flags": [], "verification": ["verified", "verified"],
             "peers": [{"status": "timeout", "flags": []}], "context_flags": [[], []], "timings_ms": {"peer_retrieve": 4000}},
            {"qid": 3, "flags": [], "verification": ["local", "local"],
             "peers": [{"status": "ok", "flags": []}], "context_flags": [[], ["score_mismatch"]]},
            {"qid": 4, "error": "timeout"},
        ]
        self.assertEqual(score.checks(rows), (2, 1, 0.5, 3.0))
        self.assertEqual(score.checks([{"qid": 1, "passage_ids": []}]), (0, 0, None, None))

    def run_score(self, answers, runs, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            answer_path = os.path.join(tmp, "answers.jsonl")
            with open(answer_path, "w") as f:
                f.writelines(json.dumps(row) + "\n" for row in answers)
            paths = []
            for name, rows in runs.items():
                paths.append(os.path.join(tmp, name + ".jsonl"))
                with open(paths[-1], "w") as f:
                    f.writelines(json.dumps(row) + "\n" for row in rows)
            argv = ["score.py", "--answers", answer_path, *extra, *paths]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out:
                score.main()
        return out.getvalue()

    def test_main_splits_home_and_peer_articles(self):
        answers = [{"qid": "h", "passage_ids": ["1-0"], "article": "1", "site": "iitd"},
                   {"qid": "p", "passage_ids": ["2-5", "2-6"], "article": "2", "site": "monash"}]
        rows = [{"qid": "h", "passage_ids": ["1-0", "2-0"], "verification": ["local", "verified"], "seconds": 1.0},
                {"qid": "p", "passage_ids": ["1-0", "2-0"], "verification": ["local", "verified"], "seconds": 3.0}]
        out = self.run_score(answers, {"run": rows}, "--home-site", "iitd")
        lines = out.splitlines()
        self.assertIn("All questions (2 questions)", out)
        self.assertIn("Article on the iitd node (1 questions)", out)
        self.assertIn("Article on a peer (1 questions)", out)
        rows_out = [line for line in lines if line.startswith("| run |")]
        # all: hit@1 0.5 (h first), MRR 0.5, article hit 1.0 (p's article at rank 2)
        self.assertEqual(rows_out[0], "| run | 0 | 0.50 | 0.50 | 0.50 | - | 0.500 | 1.00 | 2.00 | - |")
        self.assertEqual(rows_out[1], "| run | 0 | 1.00 | 1.00 | 1.00 | - | 1.000 | 1.00 | 1.00 | - |")
        self.assertEqual(rows_out[2], "| run | 0 | 0.00 | 0.00 | 0.00 | - | 0.000 | 1.00 | 3.00 | - |")
        self.assertEqual(rows_out[3], "| run | 0 | 0 | 50% | - |")

    def test_main_reads_old_answer_files(self):
        out = self.run_score([{"qid": 1, "passage_id": "g"}, {"qid": 2, "passage_id": "h"}],
                             {"one": [{"qid": 1, "passage_ids": ["g"]}, {"qid": 2, "passage_ids": ["x", "h"]}],
                              "two": [{"qid": 1, "passage_ids": ["x", "g"]}, {"qid": 2, "error": "timeout"}]})
        self.assertIn("| one | 0 | 0.50 | 1.00 | 1.00 | - | 0.750 | - | - | - |", out)
        self.assertIn("| two | 1 | 0.00 | 0.50 | 0.50 | - | 0.250 | - | - | - |", out)
        self.assertIn("higher for 0 questions, lower for 2, and at the same place for 0", out)

    def test_questions_file_limits_the_scored_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            questions = os.path.join(tmp, "q.jsonl")
            with open(questions, "w") as f:
                f.write(json.dumps({"qid": 1, "question": "?"}) + "\n")
            out = self.run_score([{"qid": 1, "passage_id": "g"}, {"qid": 2, "passage_id": "h"}],
                                 {"one": [{"qid": 1, "passage_ids": ["g"]}]}, "--questions", questions)
            self.assertIn("All questions (1 questions)", out)
            self.assertIn("| one | 0 | 1.00 |", out)
            with open(questions, "a") as f:
                f.write(json.dumps({"qid": 3, "question": "?"}) + "\n")
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.run_score([{"qid": 1, "passage_id": "g"}], {"one": []}, "--questions", questions)

    def test_home_site_needs_sites(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_score([{"qid": 1, "passage_id": "g"}], {"one": []}, "--home-site", "iitd")


PEER_A = "a" * 64
PEER_B = "b" * 64


def node_response(peers=None, peer_flags=()):
    """A /rag/query response with one local and one peer passage."""
    return {
        "retrieval": "directory",
        "answer": "",
        "contexts": [
            {"chunk_id": "doc1-0", "score": 0.8, "node_id": "me", "verification": "local", "rerank_score": 2.0},
            {"chunk_id": "doc2-3", "score": 0.7, "node_id": "peerA", "verification": "verified",
             "rerank_score": 1.0, "flags": list(peer_flags)},
        ],
        "peers": peers if peers is not None else [
            {"endpoint_id": PEER_A, "status": "ok", "chunks": 8, "selected_clusters": [3],
             "selected_via": "directory", "flags": []},
            {"endpoint_id": PEER_B, "status": "ok", "chunks": 0, "selected_clusters": [],
             "selected_via": "directory", "flags": []},
        ],
        "timings_ms": {"total": 120},
        "reranker": "Qwen/Qwen3-Reranker-0.6B",
    }


class FakeNode(http.server.BaseHTTPRequestHandler):
    """Answers POST /rag/query with `node_response()` and keeps the bodies."""
    bodies = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FakeNode.bodies.append((self.path, body))
        data = json.dumps(node_response()).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class AskQuestionsTest(unittest.TestCase):
    def test_default_body_is_the_old_local_query(self):
        self.assertEqual(ask_questions.request_body("q?", 20, 10, False),
                         {"query": "q?", "top_k": 20, "final_k": 10, "scope": "local", "rerank": False})

    def test_body_with_scope_and_retrieval(self):
        body = ask_questions.request_body("q?", 20, 10, True, scope="all", retrieval="directory")
        self.assertEqual(body["scope"], "all")
        self.assertEqual(body["retrieval"], "directory")
        self.assertTrue(body["rerank"])

    def test_summary_keeps_where_each_passage_came_from_and_the_peers(self):
        row = ask_questions.summarize(7, node_response(), 1.23456)
        self.assertEqual(row["passage_ids"], ["doc1-0", "doc2-3"])
        self.assertEqual(row["verification"], ["local", "verified"])
        self.assertEqual(row["node_ids"], ["me", "peerA"])
        self.assertEqual(row["context_flags"], [[], []])
        self.assertEqual(row["retrieval"], "directory")
        self.assertEqual([p["chunks"] for p in row["peers"]], [8, 0])
        self.assertEqual(row["seconds"], 1.235)
        self.assertEqual(ask_questions.peer_problems(row), [])

    def test_peer_problems_are_reported(self):
        peers = [
            {"endpoint_id": PEER_A, "status": "timeout", "error": "no answer in 15000 ms", "flags": []},
            {"endpoint_id": PEER_B, "status": "ok", "selected_via": "round1", "flags": ["score_mismatch"]},
        ]
        row = ask_questions.summarize(1, node_response(peers, peer_flags=["score_mismatch"]), 1.0)
        self.assertEqual(ask_questions.peer_problems(row), [
            "peer aaaaaaaaaa: timeout no answer in 15000 ms",
            "peer bbbbbbbbbb: score_mismatch",
            "peer bbbbbbbbbb: no fresh directory, used round 1",
            "passage: score_mismatch",
        ])

    def test_no_peer_asked_is_a_problem_only_when_peers_were_wanted(self):
        row = {"retrieval": "directory", "peers": []}
        self.assertEqual(ask_questions.peer_problems(row, "local"), [])
        self.assertEqual(ask_questions.peer_problems(row, "all"),
                         ["no peer was asked (the node knows no peers yet?)"])

    def test_round1_is_only_a_problem_in_directory_mode(self):
        row = {"retrieval": "two_round", "peers": [{"endpoint_id": PEER_A, "status": "ok",
                                                   "selected_via": "round1", "flags": []}]}
        self.assertEqual(ask_questions.peer_problems(row), [])

    def test_run_against_a_fake_node_sends_the_options_and_resumes(self):
        server = http.server.HTTPServer(("127.0.0.1", 0), FakeNode)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)  # cleanups run last first: shut down, then close
        self.addCleanup(server.shutdown)
        FakeNode.bodies = []
        with tempfile.TemporaryDirectory() as tmp:
            questions = os.path.join(tmp, "q.jsonl")
            with open(questions, "w") as f:
                f.write(json.dumps({"qid": "e1", "question": "Intervention: a\nComparator: b\nOutcome: c"}) + "\n")
                f.write(json.dumps({"qid": "e2", "question": "second"}) + "\n")
            out = os.path.join(tmp, "res", "out.jsonl")
            argv = ["ask_questions.py", "--api", f"http://127.0.0.1:{server.server_port}",
                    "--questions", questions, "--scope", "all", "--retrieval", "directory",
                    "--rerank", "on", "--out", out]
            for _ in range(2):  # the second run finds both answers and asks nothing
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                    ask_questions.main()
            with open(out) as f:
                rows = [json.loads(line) for line in f]
        self.assertEqual([r["qid"] for r in rows], ["e1", "e2"])
        self.assertEqual(len(FakeNode.bodies), 2)
        path, body = FakeNode.bodies[0]
        self.assertEqual(path, "/rag/query")
        self.assertEqual(body, {"query": "Intervention: a\nComparator: b\nOutcome: c", "top_k": 20,
                                "final_k": 10, "scope": "all", "rerank": True, "retrieval": "directory"})
        self.assertEqual(rows[0]["verification"], ["local", "verified"])


def sentences(*texts):
    """Monash-style sentence records; start and end are not used by the converter."""
    return [{"text": t, "start": 0, "end": 0} for t in texts]


def ei_fixture():
    """Three tiny sites: m1 at monash, b1 at bharatgen, i1 and i2 at iitd."""
    documents = {
        "m1": sentences("TITLE: \nDrug A trial\n\n\n\nABSTRACT.BACKGROUND:\nOne two.", "three four five", "six"),
        "b1": sentences("TITLE: \nWalking\n\n\nBODY:\nAa bb", "w " * 9 + "w", "cc dd"),
        "i1": sentences("no title here", "x y"),
        "i2": sentences("TITLE: \nOther\n\nText", "z"),
    }
    sites = {"monash": {"m1"}, "bharatgen": {"b1"}, "iitd": {"i1", "i2"}}
    query = "Intervention: a\nComparator: b\nOutcome: c"
    tests = {
        "monash": [{"id": 10, "docid": "m1", "query": query, "positive": [2]}],
        "bharatgen": [{"id": 20, "docid": "b1", "query": "q20", "positive": [1]},
                      {"id": 21, "docid": "b1", "query": "q21", "positive": []}],
        "iitd": [{"id": 30, "docid": "i1", "query": "q30", "positive": [0, 1]}],
    }
    return documents, sites, tests


class PrepareEvidenceInferenceTest(unittest.TestCase):
    def test_title_is_read_from_the_title_line(self):
        self.assertEqual(prepare_ei.article_title(sentences("TITLE: \nA  trial\nof B\n\n\nABSTRACT: x")),
                         "A trial of B")
        self.assertEqual(prepare_ei.article_title(sentences("Results were good.")), "")
        self.assertEqual(prepare_ei.article_title([]), "")

    def test_passages_follow_sentence_boundaries_and_carry_the_title(self):
        doc = sentences("TITLE: \nT\n\nHead: a b", "c d e", "f g", "h")
        passages = prepare_ei.article_passages("7", doc, max_words=5)
        self.assertEqual([(pid, held) for pid, _, held in passages], [("7-0", {0}), ("7-1", {1, 2}), ("7-2", {3})])
        self.assertEqual(passages[0][1], "TITLE: T Head: a b")       # already holds the title
        self.assertEqual(passages[1][1], "T\n\nc d e f g")
        self.assertEqual(passages[2][1], "T\n\nh")

    def test_a_too_long_sentence_is_cut_and_shared_by_its_passages(self):
        doc = sentences("a b", "w1 w2 w3 w4 w5 w6 w7", "c")
        passages = prepare_ei.article_passages("9", doc, max_words=3)
        self.assertEqual([p[1] for p in passages], ["a b", "w1 w2 w3", "w4 w5 w6", "w7 c"])
        self.assertEqual([sorted(p[2]) for p in passages], [[0], [1], [1], [1, 2]])
        self.assertTrue(all(len(p[1].split()) <= 3 for p in passages))

    def test_convert_corpora_questions_and_gold(self):
        documents, sites, tests = ei_fixture()
        corpora, questions, answers, stats = prepare_ei.convert(documents, sites, tests, max_words=8)
        self.assertEqual(corpora["all"], corpora["monash"] + corpora["bharatgen"] + corpora["iitd"])
        self.assertEqual({p["id"].rsplit("-", 1)[0] for p in corpora["iitd"]}, {"i1", "i2"})
        self.assertEqual([p["id"] for p in corpora["monash"]], ["m1-0", "m1-1"])
        self.assertEqual(corpora["monash"][1]["content"], "Drug A trial\n\nthree four five six")
        self.assertEqual(questions[0], {"qid": "10", "question": "Intervention: a\nComparator: b\nOutcome: c",
                                        "site": "monash"})
        gold = {a["qid"]: a["passage_ids"] for a in answers}
        self.assertEqual(gold, {"10": ["m1-1"], "20": ["b1-1", "b1-2"], "30": ["i1-0"]})
        self.assertEqual({a["qid"]: (a["article"], a["site"]) for a in answers}["20"], ("b1", "bharatgen"))
        self.assertEqual(stats["sites"]["bharatgen"]["left_out_without_gold"], ["21"])
        self.assertEqual(stats["usable_questions"], 3)
        self.assertEqual(stats["articles_without_title"], 1)
        self.assertEqual(stats["sentences_over_max_words_cut"], 1)
        self.assertEqual(stats["gold_passages_per_question"], {1: 2, 2: 1})

    def test_overlapping_or_incomplete_sites_are_refused(self):
        documents, sites, tests = ei_fixture()
        with self.assertRaises(ValueError):
            prepare_ei.convert(documents, dict(sites, iitd={"i1", "i2", "m1"}), tests)
        with self.assertRaises(ValueError):
            prepare_ei.convert(documents, dict(sites, iitd={"i1"}), tests)

    def test_a_question_about_another_sites_article_is_refused(self):
        documents, sites, tests = ei_fixture()
        tests["iitd"].append({"id": 31, "docid": "m1", "query": "q", "positive": [0]})
        with self.assertRaises(ValueError):
            prepare_ei.convert(documents, sites, tests)

    def test_identical_passages_are_reported(self):
        documents = {"a": sentences("same words"), "b": sentences("same words")}
        sites = {"monash": {"a"}, "bharatgen": {"b"}, "iitd": set()}
        tests = {"monash": [{"id": 1, "docid": "a", "query": "q", "positive": [0]}], "bharatgen": [], "iitd": []}
        stats = prepare_ei.convert(documents, sites, tests)[3]
        self.assertEqual(stats["passages_with_identical_text"], 2)
        self.assertEqual(stats["gold_passages_with_identical_text"], ["a-0"])

    def test_sample_is_fixed_and_per_site(self):
        questions = [{"qid": f"{site}{i}", "site": site} for site in prepare_ei.SITES for i in range(50)]
        first = prepare_ei.draw_sample(questions)
        self.assertEqual(first, prepare_ei.draw_sample(list(questions)))
        self.assertEqual({site: sum(q["site"] == site for q in first) for site in prepare_ei.SITES},
                         {"monash": 33, "bharatgen": 33, "iitd": 34})
        self.assertEqual(first, [q for q in questions if q in first])   # original order kept
        with self.assertRaises(ValueError):
            prepare_ei.draw_sample(questions[:10])

    def test_main_writes_every_file(self):
        documents, sites, tests = ei_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            monash = os.path.join(tmp, "monash")
            os.makedirs(os.path.join(monash, "prepared"))
            with open(os.path.join(monash, "prepared", "documents.json"), "w") as f:
                json.dump(documents, f)
            for site in prepare_ei.SITES:
                os.makedirs(os.path.join(monash, "v2", site))
                with open(os.path.join(monash, "v2", site, "documents.json"), "w") as f:
                    json.dump({d: documents[d] for d in sites[site]}, f)
                with open(os.path.join(monash, "v2", site, "test.json"), "w") as f:
                    json.dump(tests[site], f)
            out = os.path.join(tmp, "out")
            with mock.patch.object(prepare_ei, "SAMPLE_SIZES", {"monash": 1, "bharatgen": 1, "iitd": 1}), \
                    mock.patch.object(sys, "argv", ["x", "--monash", monash, "--out", out]), \
                    contextlib.redirect_stdout(io.StringIO()):
                prepare_ei.main()
            names = sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs)
            self.assertEqual(names, ["answers.jsonl", "corpus/all/evidence_inference.jsonl",
                                     "corpus/bharatgen/evidence_inference.jsonl",
                                     "corpus/iitd/evidence_inference.jsonl",
                                     "corpus/monash/evidence_inference.jsonl", "questions.jsonl",
                                     "questions_sample100.jsonl", "stats.json"])
            with open(os.path.join(out, "stats.json")) as f:
                self.assertEqual(json.load(f)["sample"], {"monash": 1, "bharatgen": 1, "iitd": 1})


if __name__ == "__main__":
    unittest.main()
