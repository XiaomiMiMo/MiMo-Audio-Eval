import runpy
import unittest
from pathlib import Path


# The package initializer also imports unrelated model-specific evaluators.
MODULE = Path(__file__).resolve().parents[1] / "slm_eval/evaluator/mmsu_evaluator.py"
MMSUEvaluator = runpy.run_path(str(MODULE))["MMSUEvaluator"]


class MMSUScoringTest(unittest.TestCase):
    def score(self, responses, thinking=False):
        evaluator = MMSUEvaluator(None, None, "instruct", thinking=thinking)
        rows = [
            dict(response=response, answer_gt="yes", choice_a="yes", choice_b="no",
                 category="test", task_name="speech")
            for response in responses
        ]
        _, categories, accuracy, count, _ = evaluator.calculate_accuracy_per_task_and_category(rows)
        self.assertEqual(count, len(rows))
        self.assertEqual(categories["test"]["total_count"], count)
        return accuracy

    def test_blank_answers_do_not_inherit_the_previous_choice(self):
        for missing in ("", "  ", "None", None):
            with self.subTest(response=missing):
                self.assertEqual(self.score(["A", missing]), 0.5)
                self.assertEqual(self.score([missing, "A"]), 0.5)

    def test_missing_answer_after_reasoning(self):
        for missing in ("<think>analysis</think>\n", None):
            with self.subTest(response=missing):
                self.assertEqual(self.score(["<think>analysis</think>A", missing], thinking=True), 0.5)

    def test_valid_choices_keep_their_scores(self):
        self.assertEqual(self.score(["A", "B", "A.", "B."]), 0.5)
