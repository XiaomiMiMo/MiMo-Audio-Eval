import json
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


def completion(score):
    message = SimpleNamespace(content=json.dumps({"result": score}))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class BigBenchJudgeTest(unittest.TestCase):
    def setUp(self):
        module = Path(__file__).resolve().parents[1] / "slm_eval/evaluator/bigbench_audio_evaluator.py"
        # No audio model or external judge is used for these protocol checks.
        dependencies = ("torch", "torch.distributed", "tqdm", "whisper", "zhconv", "openai")
        with patch.dict(sys.modules, {name: Mock() for name in dependencies}):
            evaluator = runpy.run_path(str(module))["BigBenchAudioEvaluator"]
        self.evaluator = evaluator.__new__(evaluator)
        self.evaluator.judge_model = Mock()
        self.create = self.evaluator.judge_model.chat.completions.create

    def test_invalid_scores_retry(self):
        for value in (True, False, None, "0.9", -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.create.reset_mock()
                self.create.side_effect = [completion(value), completion(0.6)]
                self.assertEqual(self.evaluator.evaluate_one_sample("ref", "hyp"), 0.6)
                self.assertEqual(self.create.call_count, 2)

    def test_valid_endpoints_and_exhausted_retries(self):
        for value in (0, 1):
            self.create.return_value = completion(value)
            self.assertEqual(self.evaluator.evaluate_one_sample("ref", "hyp"), value)
        self.create.reset_mock()
        self.create.return_value = completion(2)
        self.assertEqual(self.evaluator.evaluate_one_sample("ref", "hyp"), 0.0)
        self.assertEqual(self.create.call_count, 5)
