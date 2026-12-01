"""Test prerequisite diagnostics without a toolkit, hardware or installed compiler."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")


class Preflight(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="fw-preflight-")
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.bin = self.path / "test-bin"
        self.bin.mkdir()
        self.cuda = self.path / "cuda"
        self.env = dict(os.environ, PATH=self.bin.as_posix(), CUDA=self.cuda.as_posix(), PYTHON="test-python")

    def stub(self, location, code):
        location.parent.mkdir(parents=True, exist_ok=True)
        location.write_bytes(f"#!/bin/bash\n{code}\n".encode("ascii"))
        location.chmod(0o700)

    def invoke(self, mode, status, message, error=True):
        result = subprocess.run([BASH, "tools/preflight.sh", mode], cwd=ROOT,
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        self.assertIn(message, result.stderr if error else result.stdout)
        return result

    def test_cuda_checks_configured_path(self):
        self.invoke("cuda", 127, "CUDA toolkit not found")
        self.cuda.mkdir()
        self.invoke("cuda", 127, "Incomplete CUDA toolkit")
        self.stub(self.bin / "nvcc", "exit 0")
        self.invoke("cuda", 127, "Wrong CUDA path")
        self.stub(self.cuda / "bin/nvcc", "exit 0")
        self.invoke("cuda", 127, "g++ not found")
        self.stub(self.bin / "g++", "exit 0")
        self.assertIn("CUDA compiler:", self.invoke("cuda", 0, "Host compiler:", error=False).stdout)

    def test_cpu_only_prerequisites(self):
        self.invoke("cpu", 127, "g++ not found")
        self.stub(self.bin / "g++", "exit 0")
        self.invoke("cpu", 127, "Python interpreter not found: test-python")
        self.stub(self.bin / "test-python", "echo 'test NumPy import failure' >&2; exit 1")
        failure = self.invoke("cpu", 2, "Install NumPy for test-python")
        self.assertIn("test NumPy import failure", failure.stderr)
        self.stub(self.bin / "test-python", '[[ $1 == -c && $2 == "import numpy" ]]')
        self.invoke("cpu", 0, "CPU checks use Python: test-python", error=False)

    def test_gpu_visibility(self):
        self.invoke("gpu", 2, "No NVIDIA GPU reported")
        self.stub(self.bin / "nvidia-smi", "exit 0")
        self.invoke("gpu", 2, "No NVIDIA GPU reported")
        self.stub(self.bin / "nvidia-smi", '[[ $1 == -L ]] && echo "GPU 0: test device"')
        self.invoke("gpu", 0, "GPU 0: test device", error=False)

    def test_usage(self):
        self.invoke("other", 2, "Usage: tools/preflight.sh {cpu|cuda|gpu}")

    def test_inverse_design_shows_actual_import_failure(self):
        self.stub(self.bin / "test-python", "echo 'test SciPy import failure' >&2; exit 1")
        self.env.update(PATH=self.env["PATH"] + os.pathsep + os.environ["PATH"], OUT=self.path.as_posix() + "/run")
        result = subprocess.run([BASH, "examples/04_inverse_design/run.sh"], cwd=ROOT, env=self.env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("test SciPy import failure", result.stderr)
        self.assertIn("test-python could not import NumPy and SciPy", result.stderr)
        self.assertIn("/case_d.py", result.stderr)
        self.assertFalse((self.path / "run").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
