"""Independent material and coupled-stencil checks for the opt-in trial."""

import pathlib
import sys
import unittest

import numpy as np


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
import passive_harmonic_interface as ph


class PassiveHarmonicInterfaceTest(unittest.TestCase):
    def test_exact_spectrum_and_positive_loss(self):
        wavelength = np.linspace(250, 1100, 851)
        omega = 2*np.pi*ph.C/(wavelength*1e-9)
        for fraction, normal_square in ((0.1, 0.0), (0.37, 0.42),
                                        (0.5, 1.0), (0.9, 0.75)):
            eps_inf, poles, residues = ph.pole_residue(fraction,
                                                        normal_square)
            actual = ph.ccp_response(omega, eps_inf, poles, residues)
            expected = ph.exact_effective(omega, fraction, normal_square)
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
            self.assertGreaterEqual(float(np.min(actual.imag)), -1e-10)
            self.assertTrue(np.all(poles.real <= 0))

    def test_tustin_denominator_and_yee_spectrum(self):
        for fraction, normal_square in ((0.1, 0.0), (0.5, 0.5), (0.9, 1.0)):
            eps_inf, poles, residues = ph.pole_residue(fraction,
                                                        normal_square)
            for dx in (1e-9, 0.5e-9):
                local, den = ph.local_step_matrix(eps_inf, poles,
                                                   residues, 0.5*dx/ph.C)
                self.assertGreater(den, 0)
                self.assertLessEqual(max(abs(np.linalg.eigvals(local))), 1+1e-8)
            coupled = ph.yee_1d_step_matrix(fraction, normal_square, 1e-9)
            self.assertLessEqual(max(abs(np.linalg.eigvals(coupled))), 1+1e-8)

    def test_rejects_unmodelled_endpoint(self):
        with self.assertRaises(ValueError):
            ph.pole_residue(0, 0.5)
        with self.assertRaises(ValueError):
            ph.pole_residue(1, 0.5)


if __name__ == "__main__":
    unittest.main()
