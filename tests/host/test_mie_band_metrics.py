"""Host checks for the broadband Mie comparison gate and its reverse cases."""

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
from mie import C0, drude_eps, mie_spectrum
from mie_band_metrics import compare, fwhm, load_spectrum, main, verdict

DRUDE = (9.04603, 1.5779137936666154e16, 5e13)
RESONANCE = {"max_peak_error_ratio": 1.0, "max_fwhm_error_ratio": 1.0}


class MieBandMetricsTest(unittest.TestCase):
    def setUp(self):
        self.lam = np.linspace(300.0, 900.0, 601)
        peak = np.exp(-((self.lam - 410.0) / 25.0) ** 2)
        ext = peak + 0.1
        sca = 0.3 * peak + 0.02
        self.ref = (ext, sca, ext - sca)
        self.band = (self.lam >= 350) & (self.lam <= 470)
        self.tail = (self.lam >= 700) & (self.lam <= 900)
        error = 0.2 * peak + 0.005
        self.base = np.column_stack((self.lam, ext + error,
                                     ext + error - (sca + error), sca + error))
        self.better = np.column_stack((self.lam, ext + 0.5 * error,
                                       ext - sca, sca + 0.5 * error))

    def test_both_channels_improve_without_tail_regression(self):
        _, gates = compare(self.base, self.better, self.ref, self.band,
                           self.tail, 0.8, 0.01)
        self.assertTrue(all(gates.values()))

    def test_unchanged_spectrum_fails_improvement_gate(self):
        _, gates = compare(self.base, self.base, self.ref, self.band,
                           self.tail, 0.8, 0.01)
        self.assertFalse(gates["RMS_IMPROVEMENT"])

    def test_tail_regression_is_independent_of_band_gain(self):
        bad = self.better.copy()
        bad[self.tail, 1] += 0.1
        bad[self.tail, 3] += 0.1
        _, gates = compare(self.base, bad, self.ref, self.band,
                           self.tail, 0.8, 0.01)
        self.assertTrue(gates["RMS_IMPROVEMENT"])
        self.assertFalse(gates["TAIL"])

    def test_grid_and_symmetry_reverse_cases(self):
        shifted = self.better.copy()
        shifted[:, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "wavelength grids differ"):
            compare(self.base, shifted, self.ref, self.band, self.tail, 0.8, 0.01)
        wrong_symmetry = self.base.copy()
        wrong_symmetry[:, 1] += 0.1
        _, gates = compare(self.base, self.better, self.ref, self.band,
                           self.tail, 0.8, 0.01, wrong_symmetry, 0.005)
        self.assertFalse(gates["SYMMETRY"])

    def test_invalid_file_and_unbracketed_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "spectrum.dat"
            arr = self.base.copy()
            arr[10, 3] = float("nan")
            np.savetxt(path, arr)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_spectrum(path)
        self.assertTrue(np.isnan(fwhm(self.lam, np.ones_like(self.lam))))



def issue36_spectra(band_low=350.0, band_high=470.0, base_bias=0.1, cand_bias=None):
    """The issue #36 reproduction: 20 nm Drude sphere, synthetic perturbations of Mie.

    With cand_bias=None the candidate adds 0.2 of the band peak at the Mie peak
    sample only (smaller RMS, larger peak and width errors); otherwise the
    candidate adds cand_bias of the band peak over the whole band.
    """
    lam = np.linspace(300.0, 900.0, 501)
    ref = mie_spectrum(lam, 20.0, drude_eps(2 * np.pi * C0 / (lam * 1e-9), *DRUDE))
    band = (lam >= band_low) & (lam <= band_high)
    tail = (lam >= 700) & (lam <= 900)
    base = np.column_stack((lam, ref[0], ref[2], ref[1]))
    cand = base.copy()
    for col, exact in ((1, ref[0]), (3, ref[1])):
        peak = np.max(exact[band])
        base[band, col] += base_bias * peak
        if cand_bias is None:
            k = np.flatnonzero(band)[np.argmax(exact[band])]
            cand[k, col] += 0.2 * peak
        else:
            cand[band, col] += cand_bias * peak
    base[:, 2] = base[:, 1] - base[:, 3]
    cand[:, 2] = cand[:, 1] - cand[:, 3]
    return base, cand, ref, band, tail


class ResonanceProfileTest(unittest.TestCase):
    """Opt-in resonance profile (issue #36); the RMS-only default is tested above."""

    def setUp(self):
        self.lam = np.linspace(300.0, 900.0, 601)
        ext, sca = self.spectrum(1.0, 1.0)[:, 1], self.spectrum(1.0, 1.0)[:, 3]
        self.ref = (ext, sca, ext - sca)
        self.band = (self.lam >= 350) & (self.lam <= 470)
        self.tail = (self.lam >= 700) & (self.lam <= 900)

    def spectrum(self, amplitude, width):
        peak = amplitude * np.exp(-((self.lam - 410.0) / (25.0 * width)) ** 2)
        ext, sca = peak + 0.1, 0.3 * peak + 0.02
        return np.column_stack((self.lam, ext, ext - sca, sca))

    def judge(self, base, cand, **limits):
        return compare(base, cand, self.ref, self.band, self.tail, 0.8, 0.01,
                       resonance=dict(RESONANCE, **limits))

    def test_issue36_reproduction(self):
        base, cand, ref, band, tail = issue36_spectra()
        metrics, gates = compare(base, cand, ref, band, tail, 0.8, 0.01)
        self.assertEqual(set(gates), {"RMS_IMPROVEMENT", "TAIL", "SYMMETRY"})
        self.assertEqual(verdict(gates), "PASS")
        metrics, gates = compare(base, cand, ref, band, tail, 0.8, 0.01, resonance=RESONANCE)
        self.assertTrue(gates["RMS_IMPROVEMENT"] and gates["TAIL"])
        self.assertFalse(gates["PEAK_IMPROVEMENT"])
        self.assertFalse(gates["FWHM_IMPROVEMENT"])
        self.assertEqual(verdict(gates), "FAIL")
        for m in metrics.values():
            self.assertAlmostEqual(m["peak_error_baseline"], 0.1, places=12)
            self.assertAlmostEqual(m["peak_error_candidate"], 0.2, places=12)
            self.assertGreater(m["fwhm_error_candidate"], m["fwhm_error_baseline"])

    def test_unbracketed_fwhm_cannot_judge(self):
        base, cand, ref, band, tail = issue36_spectra(406.0, 410.0, 0.05, 0.01)
        self.assertEqual(np.count_nonzero(band), 3)
        metrics, gates = compare(base, cand, ref, band, tail, 0.8, 0.01)
        self.assertEqual(verdict(gates), "PASS")
        self.assertTrue(all(np.isnan(m["fwhm_mie_nm"]) for m in metrics.values()))
        _, gates = compare(base, cand, ref, band, tail, 0.8, 0.01,
                           resonance=dict(RESONANCE, max_fwhm_error=0.5))
        self.assertTrue(gates["PEAK_IMPROVEMENT"])
        self.assertIsNone(gates["FWHM_IMPROVEMENT"])
        self.assertIsNone(gates["FWHM_ABSOLUTE"])
        self.assertEqual(verdict(gates), "CANNOT JUDGE")

    def test_peak_only_regression_fails(self):
        _, gates = self.judge(self.spectrum(0.95, 1.5), self.spectrum(0.9, 1.0))
        self.assertTrue(gates["RMS_IMPROVEMENT"] and gates["TAIL"])
        self.assertTrue(gates["FWHM_IMPROVEMENT"])
        self.assertFalse(gates["PEAK_IMPROVEMENT"])
        self.assertEqual(verdict(gates), "FAIL")

    def test_width_only_regression_fails(self):
        _, gates = self.judge(self.spectrum(0.8, 1.1), self.spectrum(1.0, 1.15))
        self.assertTrue(gates["RMS_IMPROVEMENT"] and gates["TAIL"])
        self.assertTrue(gates["PEAK_IMPROVEMENT"])
        self.assertFalse(gates["FWHM_IMPROVEMENT"])
        self.assertEqual(verdict(gates), "FAIL")

    def test_peak_and_width_improvement_passes(self):
        _, gates = self.judge(self.spectrum(0.8, 1.3), self.spectrum(0.9, 1.1))
        self.assertEqual(verdict(gates), "PASS")
        _, gates = self.judge(self.spectrum(0.8, 1.3), self.spectrum(0.9, 1.1),
                              max_peak_error_ratio=0.1)
        self.assertFalse(gates["PEAK_IMPROVEMENT"])

    def test_absolute_limit_is_separate_from_improvement(self):
        _, gates = self.judge(self.spectrum(0.8, 1.3), self.spectrum(0.9, 1.1),
                              max_peak_error=0.01, max_fwhm_error=0.01)
        self.assertTrue(gates["PEAK_IMPROVEMENT"] and gates["FWHM_IMPROVEMENT"])
        self.assertFalse(gates["PEAK_ABSOLUTE"])
        self.assertFalse(gates["FWHM_ABSOLUTE"])
        self.assertEqual(verdict(gates), "FAIL")

    def test_unchanged_resonance_does_not_improve(self):
        _, gates = self.judge(self.spectrum(0.8, 1.3), self.spectrum(0.8, 1.3))
        self.assertFalse(gates["PEAK_IMPROVEMENT"])
        self.assertFalse(gates["FWHM_IMPROVEMENT"])

    def test_resonance_limits_are_required(self):
        base = self.spectrum(0.8, 1.3)
        for limits in ({}, {"max_peak_error_ratio": 1.0}, {"max_fwhm_error_ratio": 1.0},
                       dict(RESONANCE, max_fwhm_error_ratio=1.5),
                       dict(RESONANCE, max_peak_error=-0.1)):
            with self.assertRaises(ValueError):
                compare(base, base, self.ref, self.band, self.tail, 0.8, 0.01, resonance=limits)

    def test_cli_profiles_and_exit_codes(self):
        common = ["--radius-nm", "20", "--drude", *map(str, DRUDE), "--tail", "700", "900",
                  "--max-rms-ratio", "0.8", "--max-tail-regression", "0.01"]
        resonance = ["--profile", "resonance", "--max-peak-error-ratio", "1",
                     "--max-fwhm-error-ratio", "1"]
        cases = (
            ((), ["--band", "350", "470"], 0, "VERDICT PASS (rms-only)"),
            ((), ["--band", "350", "470", *resonance], 1, "VERDICT FAIL (resonance)"),
            ((406.0, 410.0, 0.05, 0.01), ["--band", "406", "410"], 0, "VERDICT PASS (rms-only)"),
            ((406.0, 410.0, 0.05, 0.01), ["--band", "406", "410", *resonance], 2,
             "VERDICT CANNOT JUDGE (resonance)"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for spectra_args, extra, code, last in cases:
                base, cand = issue36_spectra(*spectra_args)[:2]
                paths = [str(pathlib.Path(tmp) / name) for name in ("base.dat", "cand.dat")]
                np.savetxt(paths[0], base)
                np.savetxt(paths[1], cand)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main([*paths, *common, *extra]), code)
                lines = out.getvalue().splitlines()
                self.assertEqual(lines[-1], last)
                self.assertTrue(lines[0].startswith("PROFILE "))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([*paths, *common, "--band", "350", "470", "--max-peak-error-ratio", "1"])


if __name__ == "__main__":
    unittest.main()
