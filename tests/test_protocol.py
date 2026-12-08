import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch
from testguided.budget import example, schedule
from testguided.common import ROOT, config, init_run, read
from testguided.corpus import build, messages
from testguided.demo import demo
from testguided.experiment import make_pairs
from testguided.judge import extract, judge_sets, score
from testguided.worker import predict


class CorpusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.c = config(ROOT / "configs/experiment.json")
        self.splits = init_run(self.run, self.c)
        build(self.run, self.c, self.splits)

    def test_split_before_expansion_and_unique_private_inputs(self):
        sets = {}
        for split in ("train", "test"):
            tasks = read(self.run / f"data/{split}.json")
            private = read(self.run / f"data/{split}-private.json")
            sets[split] = {t["family"] for t in tasks}
            self.assertEqual(len(tasks), len(sets[split])*8)
            self.assertEqual(set(private), {t["id"] for t in tasks})
            for t in tasks:
                tests = t["visible"] + private[t["id"]]
                self.assertEqual(len({json.dumps(e["x"]) for e in tests}), 21)
                self.assertEqual(set(t), {"id","family","input","statement","visible"})
        self.assertTrue(sets["train"].isdisjoint(sets["test"]))

    def test_every_reference_is_accepted_by_worker(self):
        refs = read(self.run / "data/train-references.json")
        private = read(self.run / "data/train-private.json")
        for t in read(self.run / "data/train.json"):
            cases = t["visible"] + private[t["id"]]
            results = predict(refs[t["id"]], [e["x"] for e in cases])
            self.assertTrue(score(cases, results)["passed"], t["id"])

    def test_independent_heldout_examples(self):
        from testguided.corpus import FAMILIES
        checks = {"rotate_list": ([1, 2, 3], [3, 1, 2]), "longest_streak": ([1, 3, 4, 0], 2),
                  "digits_in_base": (-6, [1, 1, 0]), "run_filter": ("aaabbc", "abc"),
                  "neighbor_gap": ([0, 2, 3, 0], [1, 3]), "replace_nth": ("abaaa", "ab*a*")}
        for name, (x, y) in checks.items():
            code = "def solve(x):\n" + "\n".join("    "+s for s in FAMILIES[name][2].format(k=1,p=2).splitlines())
            self.assertEqual(predict(code, [x]), [{"value": y}], name)

    def test_regeneration_is_byte_reproducible(self):
        before = {p: p.read_bytes() for p in (self.run/"data").glob("*.json")}
        build(self.run, self.c, self.splits)
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_config_change_requires_new_run(self):
        with self.assertRaises(ValueError):
            init_run(self.run, {**self.c, "seed": 99})

    def test_demo_exposes_empty_input_bug(self):
        result = demo(self.run, self.c)["results"]["empty_input_bug"]
        self.assertTrue(result["visible"]["passed"])
        self.assertFalse(result["private"]["passed"])
        self.assertEqual(result["private"]["first_failure"]["input"], [])


class JudgeTests(unittest.TestCase):
    def test_extraction(self):
        code = "def solve(x):\n    return x"
        self.assertEqual(extract("Answer\n```python\n"+code+"\n```"), code)
        self.assertEqual(extract("def nope(x):\n    return x"), "")
        self.assertEqual(extract("Here is an answer:"), "")

    def test_strict_types_and_error_handling(self):
        self.assertFalse(score([{"x": [],"y":[1]}], [{"value":[True]}])["passed"])
        self.assertEqual(predict("def solve(x):\n    return 2 // x", [0]), [{"error": "ZeroDivisionError"}])
        self.assertEqual(predict("def solve(x):\n    return (x,)", [0]), [{"error":"ValueError"}])

    def test_hidden_labels_do_not_enter_worker(self):
        with patch("testguided.judge.predictions", side_effect=[[{"value":2}], [{"value":4}]]) as predict_mock:
            visible, hidden = judge_sets("fake", "source", [[{"x":1,"y":2}], [{"x":2,"y":5}]])
            self.assertEqual(predict_mock.call_args_list, [call("fake", "source", [1]), call("fake", "source", [2])])
            self.assertTrue(visible["passed"])
            self.assertFalse(hidden["passed"])


class BudgetTests(unittest.TestCase):
    def test_rotating_labels_preserve_full_context_and_cover_long_answer(self):
        pair = {"prompt":[9], "reference":[1,2], "filtered":[3,4,5,6,7], "labels":2}
        positions = set()
        for visit in range(3):
            ids, labels = example(pair, "filtered", visit)
            self.assertEqual(ids, [9,3,4,5,6,7])
            self.assertEqual(labels[0], -100)
            self.assertEqual(sum(v != -100 for v in labels), 2)
            positions.update(i for i, v in enumerate(labels) if v != -100)
        self.assertEqual(positions, {1,2,3,4,5})

    def test_matching_uses_first_eligible_visible_pass(self):
        class Tok:
            eos_token_id = 0
            def apply_chat_template(self, *args, **kwargs): return "p"
            def encode(self, text, **kwargs): return list(text.encode())
        tasks = [{"id": k, "visible": [], "input":"int", "statement":"return x"} for k in "abc"]
        def candidates(t):
            for i, (code, ok) in enumerate([("bad", False), ("x"*40, True), ("ans", True), ("later", True)]):
                yield {"code":code, "attempt":i, "visible":{"passed":ok and t["id"] == "a"}}
        pairs, excluded = make_pairs(tasks, {"a":"ref", "b":"ref", "c":"x"*40}, candidates, Tok(), {"max_length":10})
        self.assertEqual([(p["id"],p["attempt"]) for p in pairs], [("a",2)])
        self.assertEqual(excluded, {"b":"no visible pass", "c":"reference exceeds context"})

    def test_distributed_schedule_has_same_exposures(self):
        pairs = [{"id":i} for i in range(3)]
        order = schedule(pairs, {"epochs":2, "seed":11, "global_batch":8})
        self.assertEqual(len(order), 16)
        for start in (0, 8):
            batch = order[start:start+8]
            self.assertEqual(set(i for i, _ in batch), {0,1,2})
            self.assertEqual(sorted(batch[::2]+batch[1::2]), sorted(batch))
