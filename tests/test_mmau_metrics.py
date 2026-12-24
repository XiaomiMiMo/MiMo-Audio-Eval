import json
import runpy
import tempfile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


# Scoring existing predictions does not need the Step-Audio inference backend.
module = Path(__file__).resolve().parents[1] / "slm_eval/evaluator/mmau_evaluator.py"
backend = "slm_eval.models.step_audio2"
stub = SimpleNamespace(StepAudio2Model=object)
sys.modules.setdefault(backend, stub)
try:
    MMAUEvaluator = runpy.run_path(str(module))["MMAUEvaluator"]
finally:
    if sys.modules[backend] is stub:
        del sys.modules[backend]


class MMAUMetricsTest(unittest.TestCase):
    def test_partial_rank_files_keep_the_sample_weighted_average(self):
        evaluator = MMAUEvaluator(None, None)
        hit = dict(task="speech", choices=["yes", "no"], answer="yes", response="yes")
        miss = dict(hit, task="sound", response="no")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "predictions_rank_1.json").write_text(json.dumps([miss]))
            (root / "predictions_rank_0.json").write_text(json.dumps([hit, hit]))
            rows = evaluator.calculate_metrics(tmp)
            self.assertEqual([row["score"] for row in rows], [True, True, False])
            scores = json.loads((root / "mmau_scores.json").read_text())
            self.assertEqual(scores, {"overall": 2 / 3, "music": 0, "sound": 0, "speech": 1})

    def test_empty_batch(self):
        self.assertEqual(MMAUEvaluator(None, None).calculate_acc([]), ([], [0, 0, 0], 0))

    def test_null_response_counts_as_incorrect(self):
        for thinking in (True, False):
            with self.subTest(thinking=thinking):
                evaluator = MMAUEvaluator(None, None, thinking=thinking)
                row = dict(task="speech", choices=["yes", "no"], answer="yes", response=None)
                rows, _, score = evaluator.calculate_acc([row])
                self.assertFalse(rows[0]["score"])
                self.assertEqual(score, 0)
