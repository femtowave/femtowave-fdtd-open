"""Exercise both Example 1 plot layouts with synthetic spectra and no solver."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PLOT = ROOT / "examples/registered/01_mie_sphere/plot.py"
SPECTRUM = "fdtd_spectra_opt20_baselinecli_openspace.dat"
PNG = "mie_midir_zns.png"
SIGNATURE = b"\x89PNG\r\n\x1a\n"
COMPARISON = ("nfreq 3  max|dEXT|/max(Qext) = 0.5000 %  max|dSCA|/max(Qsca) = 0.2500 %"
              "  EXT peak: FDTD 4400.00 nm, Mie 4400.00 nm")


class ExampleOnePlot(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="ex01-plot-")
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.results = self.work / "sim_out/results"
        self.results.mkdir(parents=True)
        reference = subprocess.check_output(
            [sys.executable, str(ROOT / "tools/mie.py"), "spectrum",
             "--r-nm", "1364", "--eps", "5.0625", "--lmin", "4400", "--lmax", "8000", "--n", "3"],
        )
        spectrum = np.loadtxt(reference.splitlines())
        spectrum[0, 1] += 0.005 * spectrum[:, 1].max()
        spectrum[0, 3] += 0.0025 * spectrum[:, 3].max()
        spectrum[:, 2] = spectrum[:, 1] - spectrum[:, 3]
        np.savetxt(self.results / SPECTRUM, spectrum, header="lambda_nm EXT ABS SCA")
        (self.results / "resolved.json").write_text(json.dumps({
            "reference": {"type": "mie_sphere", "radius_nm": 1364, "eps": 5.0625,
                          "tolerance_ext": 0.009, "tolerance_sca": 0.008},
        }), encoding="utf-8")
        with (self.results / "reference.log").open("wb") as log:
            subprocess.run([sys.executable, str(ROOT / "tools/mie.py"), "compare", SPECTRUM,
                            "--r-nm", "1364", "--eps", "5.0625", "--tol-rel", "0.009",
                            "--tol-sca", "0.008"], cwd=self.results, stdout=log, check=True)
        self.reference = reference

    def plot(self, directory, *options, no_matplotlib=False):
        env = dict(os.environ)
        if no_matplotlib:
            stub = self.work / "imports"
            stub.mkdir()
            (stub / "matplotlib.py").write_text("raise ModuleNotFoundError('matplotlib')\n", encoding="utf-8")
            env["PYTHONPATH"] = str(stub) + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, str(PLOT), directory, *options], cwd=self.work,
                              capture_output=True, text=True, encoding="utf-8", env=env)

    def assert_png(self, path):
        self.assertEqual(path.read_bytes()[:len(SIGNATURE)], SIGNATURE)

    def test_wrapper_output_and_results_directory(self):
        for directory in ("sim_out", "sim_out/results"):
            with self.subTest(directory=directory):
                plotted = self.plot(directory)
                self.assertEqual(plotted.returncode, 0, plotted.stderr)
                self.assertEqual(plotted.stderr, "")
                self.assertEqual(plotted.stdout.splitlines(),
                                 [COMPARISON, f"plot: {self.results / PNG}"])
                self.assert_png(self.results / PNG)
                (self.results / PNG).unlink()
        print(f"[OK] wrapper output and results directory exit=0 and emit PNG plus recorded comparison\n{COMPARISON}")

    def test_legacy_out_d(self):
        legacy = self.work / "out/d"
        nested = legacy / "solve"
        nested.mkdir(parents=True)
        (nested / SPECTRUM).write_bytes((self.results / SPECTRUM).read_bytes())
        (legacy / "mie.dat").write_bytes(self.reference)
        plotted = self.plot("out", "--tol-d", "0.9", "0.9")
        self.assertEqual(plotted.returncode, 0, plotted.stderr)
        self.assertEqual(plotted.stderr, "")
        self.assertEqual(plotted.stdout.strip(), f"plot: {legacy.parent / PNG}")
        self.assert_png(legacy.parent / PNG)
        print("[OK] legacy out/d exit=0 and emits PNG")

    def test_visual_guide_matches_wrapper_samples_and_each_tolerance(self):
        import matplotlib.pyplot as plt

        with patch.object(sys, "argv", [str(PLOT), str(self.results)]):
            runpy.run_path(str(PLOT))
        fig = plt.gcf()
        self.addCleanup(plt.close, fig)
        ax = fig.axes[-1]
        self.assertIn("4.4–8 µm", ax.get_xlabel())
        limits = [line.get_ydata()[0] for line in ax.lines if len(line.get_ydata()) == 2]
        np.testing.assert_allclose(sorted(limits), [-0.9, -0.8, 0, 0.8, 0.9], rtol=0, atol=1e-12)
        guide = fig.legends[0]
        self.assertIn("registered tolerance: ±0.9 % EXT / ±0.8 % SCA",
                      [text.get_text() for text in guide.get_texts()])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend = guide.get_window_extent(renderer)
        self.assertGreater(legend.y0, 0)
        self.assertLess(legend.y1, ax.xaxis.label.get_window_extent(renderer).y0)

    def test_missing_matplotlib(self):
        plotted = self.plot("sim_out", no_matplotlib=True)
        self.assertEqual(plotted.returncode, 1)
        self.assertEqual(plotted.stdout.strip(), COMPARISON)
        self.assertEqual(plotted.stderr.splitlines(), [
            "plot.py: Matplotlib is required to write the PNG. Install it and rerun this command.",
        ])
        self.assertFalse((self.results / PNG).exists())
        print(f"[OK] missing plotting dependency exit=1 and preserves comparison\n{plotted.stderr.strip()}")

    def test_wrong_layout_names_searched_path(self):
        (self.results / SPECTRUM).rename(self.results.parent / SPECTRUM)
        plotted = self.plot("sim_out")
        self.assertEqual(plotted.returncode, 1)
        self.assertEqual(plotted.stdout, "")
        self.assertEqual(plotted.stderr.splitlines(), [
            f'plot.py: expected one spectrum matching {Path("sim_out/results/fdtd_spectra*.dat")} (found 0)',
        ])
        self.assertFalse((self.results / PNG).exists())
        print(f"[OK] wrong layout exit=1 and names searched path\n{plotted.stderr.strip()}")


if __name__ == "__main__":
    unittest.main()
