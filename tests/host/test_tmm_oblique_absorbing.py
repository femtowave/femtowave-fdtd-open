#!/usr/bin/env python3
"""Host gates for continuum and Yee-lattice oblique TMM power."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import o4gate
from tmm import tmm_slab
from tmm_oblique import C0, main as spectrum, stack


POWER_ATOL = 1e-12
POLARIZATIONS = ("s", "p")


def check_power(name, actual, expected):
    error = np.max(np.abs(np.asarray(actual) - expected))
    assert error <= POWER_ATOL, (name, error, actual, expected)
    print(f"  {name}, maximum absolute error {error:.3e}")


def same_bits(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes()), (a, b)


def continuum_rt(eps, thicknesses, w, angle):
    result = stack(eps, thicknesses, w, w / C0 * np.sin(np.radians(angle)),
                   include_absorption=True)
    return np.array([[result[f"{power}_{pol}"] for power in "RTA"] for pol in POLARIZATIONS])


def lattice_rt(layers, w, angle, eps_sub=None):
    return np.array([o4gate.rt(pol, layers, w, w * np.sin(np.radians(angle)), 0.5,
                               eps_sub=eps_sub, include_absorption=True)
                     for pol in POLARIZATIONS])


def test_lossless_bits():
    w = np.array([0.07, 0.23, 0.42])
    eps, thicknesses = [1, 2.25, 1.5, 1], [3, 4]
    kp = w / C0 * np.sin(np.radians(30))
    legacy = stack(eps, thicknesses, w, kp)
    with_a = stack([complex(e) for e in eps], thicknesses, w, kp, include_absorption=True)
    assert set(with_a) - set(legacy) == {"A_s", "A_p"}
    for key, value in legacy.items():
        same_bits(with_a[key], value)
    layers = [(0, 3, 2.25), (3, 7, 1.5)]
    for pol in POLARIZATIONS:
        for wi in w:
            legacy = o4gate.rt(pol, layers, wi, wi / 2, 0.5)
            with_a = o4gate.rt(pol, [(lo, hi, complex(e)) for lo, hi, e in layers],
                              wi, wi / 2, 0.5, eps_sub=1 + 0j, include_absorption=True)
            assert len(legacy) == 2 and len(with_a) == 3
            same_bits(with_a[:2], legacy)
    print("  zero imaginary permittivity preserves lossless power and amplitude bits")


def test_absorbing_film():
    frequency = 300e12
    w = 2 * np.pi * frequency
    phase = 1.2
    thickness = phase * C0 / w
    eps = 2.25 + 0.4j
    expected = np.array(tmm_slab(frequency, eps, thickness))
    check_power("normal absorbing film vs tmm.py", continuum_rt([1, eps, 1], [thickness], w, 0),
                expected)

    # Hold the physical phase and film thickness fixed as the cell size halves.
    # Cancel the second, fourth and sixth order lattice errors before comparing
    # with the continuum reference. Check each polarisation independently.
    approximations = np.array([lattice_rt([(0, n, eps)], phase / n, 0)
                               for n in (16, 32, 64, 128)])
    for order in (2, 4, 6):
        factor = 2**order
        approximations = (factor * approximations[1:] - approximations[:-1]) / (factor - 1)
    check_power("normal absorbing film, extrapolated lattice vs tmm.py", approximations[0], expected)

    for name, good, wrong in (
        ("continuum", continuum_rt([1, eps, 1], [thickness], w, 0),
         continuum_rt([1, eps.conjugate(), 1], [thickness], w, 0)),
        ("lattice", lattice_rt([(0, 16, eps)], phase / 16, 0),
         lattice_rt([(0, 16, eps.conjugate())], phase / 16, 0)),
    ):
        assert np.all(good[:, 2] > 0), (name, good)
        assert np.all(wrong[:, 2] < 0), (name, wrong)
        print(f"  {name} reversed loss sign gives A(s,p) {wrong[:, 2]}")


def test_substrate():
    for eps_sub in (2.25, 2.25 + 0.4j):
        n = np.sqrt(eps_sub)
        reflection = abs((1 - n) / (1 + n))**2
        transmission = n.real * abs(2 / (1 + n))**2
        check_power(f"normal substrate eps={eps_sub} vs Fresnel",
                    continuum_rt([1, eps_sub], [], C0, 0), [reflection, transmission, 0])

        # At normal incidence s and p are dual on the Yee grid. Match two
        # outgoing/incident Bloch waves across the last vacuum and first
        # substrate nodes to get the lattice Fresnel reflectance.
        w = 0.31
        discrete_w = 4 * np.sin(w / 4)
        q_in, q_sub = 2 * np.arcsin(discrete_w * np.sqrt([1, eps_sub]) / 2)
        f_in, f_sub = np.exp(1j * np.array([q_in, q_sub]))
        reflection = abs((f_in - f_sub) / (f_sub - 1 / f_in))**2
        check_power(f"normal lattice substrate eps={eps_sub} vs lattice Fresnel",
                    lattice_rt([], w, 0, eps_sub), [reflection, 1 - reflection, 0])

    continuum_energy = []
    lattice_energy = []
    for angle in (0, 30, 60):
        for eps_sub in (2.25, 2.25 + 0.4j):
            # Even a lossy substrate must receive all power that leaves a
            # lossless finite stack. Its dissipation is counted in T.
            continuum = continuum_rt([1, 1.2, 3.6, eps_sub], [0.7, 1.1], C0, angle)
            continuum_energy.append(continuum[:, 0] + continuum[:, 1])
            for edge in (7.25, 7.75):
                lattice = lattice_rt([(0.25, 3.25, 1.2), (3.25, edge, 3.6)], 0.31, angle, eps_sub)
                lattice_energy.append(lattice[:, 0] + lattice[:, 1])
    check_power("continuum lossless stack, s/p at 0/30/60 deg, R+T", continuum_energy, 1)
    check_power("lattice lossless stack, s/p at 0/30/60 deg, R+T", lattice_energy, 1)


def test_cli():
    args = ["spectrum", "--deg", "30", "--layer", "100", "2.25+0.4j",
            "--substrate", "1.5+0.1j", "--lmin", "900", "--lmax", "1000", "--n", "2"]
    legacy, extended = StringIO(), StringIO()
    with redirect_stdout(legacy):
        assert spectrum(args) == 0
    with redirect_stdout(extended):
        assert spectrum(args + ["--absorption"]) == 0
    for old, new in zip(legacy.getvalue().splitlines(), extended.getvalue().splitlines(), strict=True):
        assert new.split()[:len(old.split())] == old.split(), (old, new)
    assert extended.getvalue().splitlines()[1].endswith(" As Ap")
    assert np.all(np.loadtxt(StringIO(extended.getvalue()))[:, -2:] > 0)

    with TemporaryDirectory() as tmp:
        powers = lattice_rt([(0.25, 7.25, 2.25 + 0.4j)], 0.31, 0, 1.5 + 0.1j)
        data = Path(tmp) / "spectra.dat"
        with data.open("w") as stream:
            stream.write("# kx=0 ky=0 S=0.5 pol=s\n")
            np.savetxt(stream, [[w, 0, 0, 0, *powers[0, :2], sum(powers[0, :2])] for w in (0.31, 0.31)])
        out = StringIO()
        with redirect_stdout(out):
            assert o4gate.main(["o4gate.py", "dtmm", str(data), "s", "60", str(POWER_ATOL),
                                "0.25,7.25,2.25+0.4j", "--substrate", "1.5+0.1j", "--spectrum"]) == 0
        assert out.getvalue().splitlines()[0] == "# omega theta_vac_deg R T A"
        check_power("dtmm spectrum columns R/T/A", np.loadtxt(StringIO(out.getvalue()))[:, 2:], powers[0])


if __name__ == "__main__":
    test_lossless_bits()
    test_absorbing_film()
    test_substrate()
    test_cli()
    print("oblique TMM absorbing-layer and substrate checks passed")
