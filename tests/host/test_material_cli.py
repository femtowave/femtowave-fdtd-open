"""Exercise the material validator's copyable commands and input errors."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
VALID = "materials/Ag_JC1972_5P.json"
WARN = "materials/Ag_SCP_M3.json"


class MaterialCLI(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run([sys.executable, "tools/check_material_json.py", *args],
                              cwd=ROOT, capture_output=True, text=True)

    def test_help_and_missing_file(self):
        help_result = self.invoke("--help")
        self.assertEqual(help_result.returncode, 0)
        for flag in ("--band", "--courant", "--strict", "--selftest"):
            self.assertIn(flag, help_result.stdout)
        missing = self.invoke("no-such-material.json")
        self.assertEqual(missing.returncode, 2)
        self.assertEqual(missing.stdout, "")
        self.assertIn("no-such-material.json", missing.stderr)
        self.assertEqual(len(missing.stderr.splitlines()), 1)

    def test_flags_interleaved_with_multiple_files(self):
        flags = ("--band", "300", "900", "--courant", "0.5", "--strict")
        leading = self.invoke(*flags, VALID, WARN)
        interleaved = self.invoke(VALID, *flags, WARN)
        trailing = self.invoke(VALID, WARN, *flags)
        self.assertEqual(leading.returncode, 1, leading.stdout + leading.stderr)
        self.assertIn("**WARNING**", leading.stdout)
        for result in (interleaved, trailing):
            self.assertEqual((result.returncode, result.stdout, result.stderr),
                             (leading.returncode, leading.stdout, leading.stderr))
        self.assertEqual(self.invoke(WARN).returncode, 0)
        self.assertEqual(self.invoke(VALID, "--strict").returncode, 0)
        bad_band = self.invoke(VALID, "--band", "900", "300")
        self.assertEqual(bad_band.returncode, 2)
        self.assertIn("ascending order", bad_band.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
