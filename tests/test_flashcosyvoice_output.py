import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torchaudio


SCRIPT = Path(__file__).resolve().parents[1] / "slm_eval/models/src_step_audio/flashcosyvoice/cli.py"


class OutputTest(unittest.TestCase):
    def test_metadata_is_written_beside_the_recording(self):
        dependencies = {
            name: Mock() for name in (
                "onnxruntime", "s3tokenizer", "flashcosyvoice.config",
                "flashcosyvoice.cosyvoice2", "flashcosyvoice.utils.audio",
            )
        }
        with patch.dict(sys.modules, dependencies):
            save = runpy.run_path(str(SCRIPT))["save_file_async"]

        def write_audio(path, waveform, sample_rate):
            Path(path).write_bytes(b"audio")

        for name in ("take.wav", "batch/clip.WAV", "batch.wav/clip.wav", "audio/clip.wav.v2.wav"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                path = Path(root) / name
                timing = {"dataloader_time": 0.25, "model_inference_time": 0.75, "batch_size": 2}
                previous = os.getcwd()
                try:
                    os.chdir(root)
                    with patch.object(torchaudio, "save", write_audio):
                        duration = save(torch.zeros(1, 24000), [1], [2], {"wav": name}, timing)
                finally:
                    os.chdir(previous)
                self.assertEqual(duration, 1)
                self.assertEqual(path.read_bytes(), b"audio")
                meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual(meta["wav"], name)
                self.assertEqual(meta["timing_stats"]["rtf"], 0.5)
