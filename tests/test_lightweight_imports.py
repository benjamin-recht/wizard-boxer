"""The text helpers and CLI help should work without the model and data stacks."""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LightweightImportsTest(unittest.TestCase):
    def test_help_without_site_packages(self):
        for script in ("predict.py", "06_evaluate.py", "07_eval_editlens.py"):
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, "-S", script, "--help"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--model", result.stdout)

    def test_text_helpers_without_site_packages(self):
        code = (
            "from data_utils import make_windows, normalize_text\n"
            "print(len(make_windows(normalize_text('word ' * 600))))"
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "3")
