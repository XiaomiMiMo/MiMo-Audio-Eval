import contextlib
import io
import unittest

from main import parse_args


class ThinkingModeTest(unittest.TestCase):
    def test_cli_produces_booleans_for_both_stages(self):
        for stage in ("infer", "calculate"):
            args = ["--model", "test", "--dataset", "mmsu", "--task", "mmsu",
                    "--output-dir", "out", "--exec-mode", stage]
            self.assertIs(parse_args(args).thinking, False)
            for value, expected in [("True", True), ("false", False), ("1", True), ("0", False)]:
                with self.subTest(stage=stage, value=value):
                    self.assertIs(parse_args(args + ["--thinking", value]).thinking, expected)

            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                parse_args(args + ["--thinking", "invalid"])
            self.assertEqual(caught.exception.code, 2)
