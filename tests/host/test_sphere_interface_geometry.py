"""Host checks for the sphere interface geometry prototype."""

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
from sphere_interface_geometry import classify_centres, yee_map


class SphereInterfaceGeometryTest(unittest.TestCase):
    def test_cell_bounds(self):
        c = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0],
                      [30.0, 0.0, 0.0]])
        inside, outside, interface = classify_centres(c, 20.0, 1.0)
        self.assertEqual(inside.tolist(), [True, False, False])
        self.assertEqual(outside.tolist(), [False, False, True])
        self.assertEqual(interface.tolist(), [False, True, False])

    def test_component_rotation_and_volume(self):
        exact = 4 * np.pi * 20.0 ** 3 / 3
        volumes = []
        for component in ("Ex", "Ey", "Ez"):
            centres, fraction, positions, normals = yee_map(20.0, 1.0,
                                                             component, 8)
            self.assertEqual(len(positions), 7538)
            self.assertTrue(np.all((fraction >= 0) & (fraction <= 1)))
            self.assertTrue(np.allclose(np.linalg.norm(normals, axis=1), 1.0))
            volumes.append(float(np.sum(fraction)))
            staircase = np.count_nonzero(np.sum(centres ** 2, axis=1) <= 400)
            self.assertLess(abs(volumes[-1] / exact - 1),
                            abs(staircase / exact - 1))
        np.testing.assert_allclose(volumes, [volumes[0]] * 3, rtol=0, atol=1e-9)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            yee_map(20.0, 0.0)
        with self.assertRaises(ValueError):
            yee_map(20.0, 1.0, "H")
        with self.assertRaises(ValueError):
            yee_map(20.0, 1.0, subdivisions=0)


if __name__ == "__main__":
    unittest.main()
