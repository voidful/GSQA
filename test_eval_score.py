import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from eval_score import compute_f1_score, exact_match, join_answers, nmsqa, score


class ScoreTests(unittest.TestCase):
    def test_repeat_preserves_inputs(self):
        predictions = ["Blue blue."]
        self.assertEqual(exact_match(predictions, ["The blue blue"]), 100)
        self.assertEqual(compute_f1_score(predictions, ["blue blue"]), 100)
        self.assertAlmostEqual(compute_f1_score(predictions, ["blue"]), 200 / 3)
        self.assertEqual(predictions, ["Blue blue."])

    def test_blank(self):
        rows = [{"pred": "", "gt": "answer"}, {"pred": "", "gt": ""}]
        self.assertEqual(score(rows)["f1"], 50)
        self.assertEqual(score(rows)["empty_predictions"], 2)

    def test_modes(self):
        rows = [{"pred": "臺北。", "gt": ["台北", "臺北"]}]
        self.assertEqual(score(rows, "literal")["exact_match"], 0)
        self.assertEqual(score(rows, "chars")["exact_match"], 100)
        self.assertEqual(score([{"pred": "台北", "gt": "臺北"}], "chars")["f1"], 50)

    def test_alignment(self):
        preds = [{"id": "b", "pred": "north"}, {"id": "a", "pred": "south"}]
        refs = [{"id": "a", "gt": "south"}, {"id": "b", "gt": "north"}]
        self.assertEqual(score(join_answers(preds, refs))["exact_match"], 100)
        for bad in (preds[:1], preds * 2, [{"pred": "test"}]):
            with self.assertRaises(ValueError):
                join_answers(bad, refs)

    def test_bad_rows(self):
        for rows in ([], [{"gt": "x"}], [{"pred": "x", "gt": []}], [{"pred": None, "gt": "x"}]):
            with self.assertRaises(ValueError):
                score(rows)

    def test_cli(self):
        root = Path(__file__).parent
        out = subprocess.check_output([sys.executable, "-S", str(root / "eval_score.py"),
                                       str(root / "examples/answers.json"), "--mode", "chars", "--json"])
        result = json.loads(out)
        self.assertEqual(result["f1"], 60)
        self.assertAlmostEqual(result["exact_match"], 100 / 3)

    def test_hubert_comparisons(self):
        examples = [{"hubert_100_answer_unit": "1", "answers": {"text": ["red red"]}}]
        fake = SimpleNamespace(load_dataset=lambda _: dict(train=examples, dev=examples))
        with patch.dict(sys.modules, {"datasets": fake}), \
                patch("eval_score.read_rows", return_value=[{"gt": "red red", "pred": "red red"}]), \
                patch("builtins.print") as output:
            nmsqa()
        self.assertEqual(output.call_count, 12)
        self.assertTrue(all(str(args.args[0]).endswith("100.0") for args in output.call_args_list))


if __name__ == "__main__":
    unittest.main()
