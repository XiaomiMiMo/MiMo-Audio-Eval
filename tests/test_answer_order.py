"""Parse text responses without loading inference backends."""

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class AnswerOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "slm_eval/evaluator"
        backends = {
            "slm_eval.models.kimi_audio": SimpleNamespace(KimiAudioModel=object),
            "slm_eval.models.step_audio2": SimpleNamespace(StepAudio2Model=object),
        }
        with patch.dict(sys.modules, backends):
            cls.parsers = {
                name: runpy.run_path(str(root / f"{name}_evaluator.py"))["extract_answer"]
                for name in ("mmau", "mmar")
            }

    def test_last_marker_wins_in_response_order(self):
        for name, parse in self.parsers.items():
            for text in (
                "Answer: A\nThe correct choice is **B**",
                "The correct answer is A\nAnswer: B",
                "Answer - A\nCORRECT ANSWER IS: B",
            ):
                with self.subTest(name=name, text=text):
                    self.assertEqual(parse(text), {"answer": "B", "all_candidates": ["A", "B"]})

    def test_fallback_and_comma_splitting(self):
        for name, parse in self.parsers.items():
            with self.subTest(name=name):
                self.assertEqual(parse("**A** then **B**")["answer"], "B")
                self.assertEqual(parse("Answer: A, B", split_on_commas=True)["answer"], "A")
                self.assertEqual(parse(None)["answer"], "")
