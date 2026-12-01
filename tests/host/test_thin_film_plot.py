"""Check the drawn sample markers use the registered angle selection for part b."""
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLOT = Path(__file__).resolve().parents[2] / "examples/registered/02_thin_film_RTA/plot.py"


class ThinFilmPlot(unittest.TestCase):
    def test_angle_caps_and_evanescent_rows(self):
        with TemporaryDirectory() as work:
            out = Path(work)
            data = np.zeros((6, 8))
            data[:, 1] = wavelengths = [40, 50, 60, 70, 80, 90]
            data[:, 3] = [-1, 0, 50, 51, 90, 91]
            data[:, 4:6] = [0.25, 0.75]
            for tag in ("n0", "s30", "p30"):
                np.savetxt(out / f"b_{tag}.dat", data)
            with patch.object(sys, "argv", [str(PLOT), work]):
                runpy.run_path(str(PLOT))
            self.assertTrue((out / "thin_film_example.png").is_file())
            fig = plt.gcf()
            self.addCleanup(plt.close, fig)
            ax = fig.axes[0]
            self.assertEqual(len(ax.lines), 6)
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), wavelengths)
            self.assertEqual(len(ax.collections), 6)
            for collection, expected in zip(ax.collections, ([50, 60, 70, 80],) * 2 + ([50, 60],) * 4):
                np.testing.assert_array_equal(collection.get_offsets()[:, 0], expected)
            self.assertIn("s30/p30 ≤ 50°", ax.get_xlabel())

    def test_missing_spectra_diagnostic(self):
        with TemporaryDirectory() as work, patch.object(sys, "argv", [str(PLOT), work]):
            with self.assertRaisesRegex(SystemExit, "no finished thin-film spectra"):
                runpy.run_path(str(PLOT))


if __name__ == "__main__":
    unittest.main(verbosity=2)
