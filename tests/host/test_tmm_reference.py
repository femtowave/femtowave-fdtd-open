"""Registered analytic and input checks for the continuum transfer-matrix reference."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from tmm_reference import transfer_matrix_method


ATOL = 1e-12
WAVELENGTH = 600e-9
FREQ = np.array([3e8 / WAVELENGTH])
GLASS = 1.5


def evaluate(layers=(), substrate=1.0, angle=0, polarization='TE', incident=1.0):
    """Evaluate a film or interface between nonmagnetic media."""
    thickness, indices = zip(*layers) if layers else ((), ())
    n = [np.full(FREQ.shape, index, dtype=complex) for index in indices]
    n_inc = np.full(FREQ.shape, incident, dtype=complex)
    n_sub = np.full(FREQ.shape, substrate, dtype=complex)
    return transfer_matrix_method(thickness, n, [1 / index for index in n], FREQ,
                                  (n_inc, 1 / n_inc), (n_sub, 1 / n_sub), angle, polarization)


class TestTmmReference(unittest.TestCase):
    def assert_close(self, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL, equal_nan=False)

    def test_air_glass_interface(self):
        r, t, _, _, _ = evaluate(substrate=GLASS)
        expected_r = ((GLASS - 1) / (GLASS + 1))**2
        self.assert_close(r, expected_r)
        self.assert_close(t, 1 - expected_r)

    def test_quarter_wave_antireflection_layer(self):
        index = np.sqrt(GLASS)
        r, t, _, _, _ = evaluate([(WAVELENGTH / (4 * index), index)], substrate=GLASS)
        self.assertLess(r.item(), 1e-30)
        self.assert_close(t, 1)

    def test_lossy_slab(self):
        r, t, a, _, _ = evaluate([(WAVELENGTH / 2, GLASS + 0.1j)])
        self.assert_close(r + t + a, 1)
        self.assertGreater(a.item(), 0)

    def test_oblique_lossless_slab(self):
        for polarization in ('TE', 'TM'):
            with self.subTest(polarization=polarization):
                r, t, _, _, _ = evaluate([(WAVELENGTH / 2, GLASS)],
                                          angle=30, polarization=polarization)
                self.assert_close(r + t, 1)

    def test_te_at_brewster_angle(self):
        angle = np.degrees(np.arctan(GLASS))
        r, t, _, _, _ = evaluate(substrate=GLASS, angle=angle)
        self.assert_close(r + t, 1)

    def test_tm_at_brewster_angle(self):
        angle = np.degrees(np.arctan(GLASS))
        r, t, _, _, _ = evaluate(substrate=GLASS, angle=angle, polarization='TM')
        self.assert_close(r, 0)
        self.assert_close(t, 1)

    def test_tm_fresnel_at_60_degrees(self):
        angle = np.deg2rad(60)
        cos_incident = np.cos(angle)
        cos_substrate = np.sqrt(1 - (np.sin(angle) / GLASS)**2)
        rp = ((GLASS * cos_incident - cos_substrate)
              / (GLASS * cos_incident + cos_substrate))
        r, t, _, _, _ = evaluate(substrate=GLASS, angle=60, polarization='TM')
        self.assert_close(r, rp**2)
        self.assert_close(t, 1 - rp**2)

    def test_lossless_slab_total_internal_reflection(self):
        # n_inc * sin(30 deg) = 0.75, above the layer and substrate indices.
        # The incident wave propagates and neither lower-index medium supports
        # a propagating transmitted wave.
        for polarization in ('TE', 'TM'):
            with self.subTest(polarization=polarization):
                r, t, a, _, _ = evaluate([(WAVELENGTH / 2, 0.5)], substrate=0.625,
                                         angle=30, polarization=polarization, incident=GLASS)
                self.assert_close(r, 1)
                self.assert_close(t, 0)
                self.assert_close(a, 0)


class TestTmmInputs(unittest.TestCase):
    def test_invalid_polarization(self):
        with self.assertRaisesRegex(ValueError, "polarization must be 'TE' or 'TM'"):
            evaluate(polarization='XY')

    def test_evanescent_incidence(self):
        for angle in (-60, 60):
            with self.subTest(angle=angle):
                with self.assertRaisesRegex(ValueError, "no propagating incident wave"):
                    evaluate(angle=angle, incident=GLASS)

    def test_complex_incident_index(self):
        with self.assertRaisesRegex(ValueError, "incident index must be real"):
            evaluate(incident=GLASS + 0.01j)

    def test_complex_substrate_index(self):
        with self.assertRaisesRegex(ValueError, "substrate index must be real"):
            evaluate(substrate=GLASS + 0.01j)

    def test_mismatched_layer_counts(self):
        air = np.ones_like(FREQ)
        medium = (air, air)
        for indices, impedances in (([], [air]), ([air], [])):
            with self.subTest(indices=len(indices), impedances=len(impedances)):
                with self.assertRaisesRegex(ValueError, "lists must have the same length"):
                    transfer_matrix_method([WAVELENGTH], indices, impedances, FREQ, medium, medium)

    def test_mismatched_frequency_arrays(self):
        air = np.ones_like(FREQ)
        short = air[:0]
        long = np.ones(2)
        medium = (air, air)
        cases = (
            ("layer index", [short], [air], medium, medium),
            ("layer impedance", [air], [long], medium, medium),
            ("incident index and impedance", [air], [air], (short, air), medium),
            ("incident index and impedance", [air], [air], (air, long), medium),
            ("substrate index and impedance", [air], [air], medium, (long, air)),
            ("substrate index and impedance", [air], [air], medium, (air, short)),
        )
        for message, indices, impedances, incident, substrate in cases:
            with self.subTest(message=message, incident=incident, substrate=substrate):
                with self.assertRaisesRegex(ValueError, f"{message} array.* one value per frequency"):
                    transfer_matrix_method([WAVELENGTH], indices, impedances, FREQ, incident, substrate)

    def test_malformed_exterior_pair(self):
        air = np.ones_like(FREQ)
        with self.assertRaisesRegex(ValueError, "incident medium must contain an index and an impedance"):
            transfer_matrix_method([], [], [], FREQ, (air,), (air, air))

    def test_negative_thickness(self):
        with self.assertRaisesRegex(ValueError, "layer thicknesses must be non-negative"):
            evaluate([(-WAVELENGTH / 2, GLASS)])


if __name__ == '__main__':
    unittest.main(verbosity=2)
