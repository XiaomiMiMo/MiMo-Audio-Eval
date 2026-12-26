import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def text_evaluator():
    # Text-only evaluation needs no speech models or audio files.
    path = Path(__file__).resolve().parents[1] / "slm_eval/evaluator/speechmmlu_evaluator.py"
    with patch.dict(sys.modules, {
        "funasr": SimpleNamespace(AutoModel=None),
        "transformers": SimpleNamespace(WhisperProcessor=None, WhisperForConditionalGeneration=None),
        "scipy": SimpleNamespace(),
        "zhconv": SimpleNamespace(),
        "soundfile": SimpleNamespace(),
    }):
        cls = runpy.run_path(str(path))["SpeechMMLUEvaluator"]
    return cls(None, SimpleNamespace(lang="en"), "speechmmlu_t2t")


class SpeechMMLUAnswerTest(unittest.TestCase):
    def setUp(self):
        self.parse = text_evaluator().get_answer_from_output_text

    def test_words_are_not_answers(self):
        for text in ("optional", "adoption bias", "an option can vary", "option AB"):
            with self.subTest(text=text):
                self.assertEqual(self.parse(text), -1)

    def test_false_match_does_not_hide_the_actual_choice(self):
        self.assertEqual(self.parse("The optional part is omitted. Option D."), 3)
        self.assertEqual(self.parse("Adoption can vary. The answer is option B."), 1)

    def test_spaced_and_compact_answers(self):
        for index, letter in enumerate("ABCD"):
            self.assertEqual(self.parse(f"Option {letter}."), index)
            self.assertEqual(self.parse(f"option{letter.lower()}"), index)
