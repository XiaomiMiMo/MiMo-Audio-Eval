import runpy
import unittest
from pathlib import Path


module = Path(__file__).resolve().parents[1] / "slm_eval/evaluator/mmau_pro_evaluator.py"
evaluator = runpy.run_path(str(module))
extract_scores = evaluator["extract_scores_from_evaluation"]


class JudgeScoreTest(unittest.TestCase):
    criteria = "CORRECTNESS: 4\nRELEVANCE: 4\nCOMPLETENESS: 3\nCLARITY: 2"

    def test_explicit_overall_is_preserved(self):
        for overall in ("3", "3.0", "3.25"):
            with self.subTest(overall=overall):
                scores = extract_scores(self.criteria + "\nOVERALL: " + overall)
                self.assertEqual(scores["overall"], float(overall))

    def test_missing_overall_uses_criteria(self):
        self.assertEqual(extract_scores(self.criteria)["overall"], 3.25)
        self.assertEqual(extract_scores("CORRECTNESS: 5")["overall"], 3.5)
