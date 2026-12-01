"""Host contract for the index and array conventions in the Case D README."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from femtowave import design as fd, flux as fx  # noqa: E402

AXIS_ORDER = "Box shape must follow x, z, y order"
RTOL = 1e-12


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def box_contract():
    # Distinct extents and endpoints expose any axis exchange.
    box = fd.Box(1, 1, 3, 4, 1, 3)
    require(box.as_json() == {"i": [1, 1], "k": [3, 4], "j": [1, 3]},
            "Box positional pairs must map to i, k, j")
    require(box.shape == (1, 2, 3), AXIS_ORDER)
    # On a four-cell, 1 nm grid the integer node at the negative edge is 1.
    # box_nm takes physical (x, y, z), whereas Box stores (x, z, y).
    snapped = fd.GridInfo(4, 1.0).box_nm((-2, -1, 0.5), (0, 2, 1))
    require(snapped == box, "Physical edge and inclusive bounds must map to one-based solver indices")
    design = fd.Box(20, 81, 17, 74, 20, 81)
    require(design.as_json() == {"i": [20, 81], "k": [17, 74], "j": [20, 81]}
            and design.shape == (62, 58, 62), "DES_D bounds and shape")


def permittivity_contract(directory):
    box = fd.Box(1, 2, 3, 5, 7, 10)
    samples = product(range(2), range(3), range(4))
    values = [100 * i + 10 * k + j + 1 for i, k, j in samples]
    components = tuple(np.asfortranarray(np.array(values).reshape(2, 3, 4) + offset)
                       for offset in (0, 1000, 2000))
    design = fd.Design([500.0]).region("design", box)
    design.design_map("design", components, (1.0, 3000.0)).write(directory / "design.json")
    eps = directory / "eps.bin"
    payload = eps.read_bytes()
    require(struct.unpack_from("<5i", payload, 8) == (1, 2, 3, 4, 0),
            "Permittivity file extents must follow x, z, y order")
    expected = [value + offset for offset in (0, 1000, 2000) for value in values]
    np.testing.assert_array_equal(np.frombuffer(payload[28:], dtype="<f8"), expected)
    for actual, component in zip(fd.read_eps_map(eps), components):
        require(actual.shape == (2, 3, 4) and actual.flags.c_contiguous,
                "Permittivity arrays must be C-ordered (ni, nk, nj)")
        np.testing.assert_array_equal(actual, component)


def region_contract(directory):
    # Independent file fixture. Encode all indices so equal x and y extents
    # cannot hide a transpose. Each spatial sample has three wavelengths.
    indices = list(product(range(40, 62), range(84, 86), range(40, 62), range(3)))
    values = [100000 * i + 1000 * k + 10 * j + wavelength for i, k, j, wavelength in indices]
    slab = directory / "region.bin"
    wavelengths = (500.0, 600.0, 700.0)
    with slab.open("wb") as out:
        out.write(b"FWDFTREG")
        out.write(struct.pack("<10i", 1, 22, 2, 22, 3, 1, 40, 84, 40, 0))
        out.write(struct.pack("<7d", 4e-9, 4e-9, 4e-9, 1e-18, 51.0, 51.0, 51.0))
        out.write(struct.pack("<6d3i", *wavelengths, 1e15, 2e15, 3e15, 1, 2, 3))
        for offset in (0, 10, 20):
            out.write((np.asarray(values, dtype="<c16") + offset * 1j).tobytes())

    region = fd.read_region(slab)
    require(region.box == fd.Box(40, 61, 84, 85, 40, 61)
            and region.box.as_json() == {"i": [40, 61], "k": [84, 85], "j": [40, 61]},
            "SLAB_D must reconstruct its global, inclusive bounds")
    np.testing.assert_array_equal(region.lambda_nm, wavelengths)
    for component, offset in zip((region.ex, region.ez, region.ey), (0, 10, 20)):
        require(component.shape == (22, 2, 22, 3) and component.flags.c_contiguous,
                "Region DFT arrays must be C-ordered (ni, nk, nj, K)")
        actual = [component[i - 40, k - 84, j - 40, wavelength] for i, k, j, wavelength in indices]
        np.testing.assert_array_equal(actual, np.asarray(values) + offset * 1j)


def patch_contract():
    slab = fd.Box(40, 61, 84, 85, 40, 61)
    monitor = fx.Patch(k=0, i0=0, i1=20, j0=0, j1=20, normal=1.0)
    monitor.check(slab.shape)
    dx = dy = dz = 4e-9
    dt = 1e-18
    omega = np.array([1e15])
    alpha = 1j / (fx.omega_tilde(omega, dt) * fx.MU0)
    ex, ez, ey = (np.zeros((*slab.shape, 1), dtype=complex) for _ in range(3))

    def set_sample(component, i, k, j, value):
        component[i - slab.i0, k - slab.k0, j - slab.j0, 0] = value

    # Phase steps at the two endpoints of the inclusive local patch.
    set_sample(ex, 40, 84, 40, 1)
    set_sample(ex, 40, 85, 40, -1j)
    set_sample(ex, 60, 84, 60, 2)
    set_sample(ex, 60, 85, 60, -2j)
    # The x=61 and y=61 Ez neighbours enter the curl on z=84 only.
    set_sample(ez, 61, 84, 60, 3)
    set_sample(ez, 60, 84, 61, 5)
    set_sample(ez, 61, 85, 60, 7)
    set_sample(ez, 60, 85, 61, 11)

    hx, hy = fx.h_on_patch(ex, ez, ey, monitor, omega, dt, dx, dy, dz)
    require(hx.shape == hy.shape == (21, 21, 1), "Patch must include both i and j endpoints")
    expected_x = np.zeros_like(hx)
    expected_y = np.zeros_like(hy)
    expected_y[0, 0] = alpha * (-1 - 1j) / dz
    expected_x[20, 20] = alpha * 5 / dy
    expected_y[20, 20] = alpha * ((-2 - 2j) / dz - 3 / dx)
    np.testing.assert_allclose(hx, expected_x, rtol=RTOL, atol=0)
    np.testing.assert_allclose(hy, expected_y, rtol=RTOL, atol=0)

    # Unequal nonzero offsets expose an i/j swap hidden by the square patch.
    set_sample(ex, 42, 84, 45, 0)
    set_sample(ex, 42, 85, 45, 4j)
    point = fx.Patch(k=0, i0=2, i1=2, j0=5, j1=5)
    _, point_hy = fx.h_on_patch(ex, ez, ey, point, omega, dt, dx, dy, dz)
    np.testing.assert_allclose(point_hy, (alpha * 4j / dz).reshape(1, 1, 1), rtol=RTOL, atol=0)
    set_sample(ex, 42, 85, 45, 0)

    # Reject negative offsets and ranges missing the required upper neighbour.
    for invalid in (replace(monitor, k=-1), replace(monitor, k=1),
                    replace(monitor, i0=-1), replace(monitor, i1=21),
                    replace(monitor, j0=-1), replace(monitor, j1=21)):
        with np.testing.assert_raises(ValueError):
            invalid.check(slab.shape)

    # Isolate the +z phase step: the tangential E average spans both planes.
    ez.fill(0)
    positive = fx.flux(ex, ez, ey, monitor, omega, dt, dx, dy, dz)
    negative = fx.flux(ex, ez, ey, replace(monitor, normal=-1.0), omega, dt, dx, dy, dz)
    expected_power = 5 * 0.5 * dx * dy * alpha.imag / dz
    require(np.all(positive > 0), "Normal +1 must count +z flux positive")
    np.testing.assert_allclose(positive, expected_power, rtol=RTOL, atol=0)
    np.testing.assert_array_equal(negative, -positive)


def reverse_axis_order():
    original_shape = fd.Box.shape

    def swapped_shape(box):
        ni, nk, nj = original_shape.__get__(box)
        return ni, nj, nk

    with patch.object(fd.Box, "shape", property(swapped_shape)):
        try:
            box_contract()
        except AssertionError as error:
            require(str(error) == AXIS_ORDER, f"Reverse case failed for another reason: {error}")
        else:
            raise AssertionError("The x, y, z mutation escaped the Box contract")


def run_gate(name, check, *args):
    try:
        check(*args)
    except Exception as error:
        print(f"[FAIL] {name}: {error}")
        return False
    print(f"[OK] {name}")
    return True


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        results = (
            run_gate("I172-BOX", box_contract),
            run_gate("I172-EPS-ORDER", permittivity_contract, directory),
            run_gate("I172-DFT-ORDER", region_contract, directory),
            run_gate("I172-PATCH", patch_contract),
            run_gate("I172-REVERSE-AXIS", reverse_axis_order),
        )
    sys.exit(0 if all(results) else 1)
