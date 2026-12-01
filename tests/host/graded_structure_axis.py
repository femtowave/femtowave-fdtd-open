"""Host regression for a periodic graded z axis with a structure file."""

import json
import os
from pathlib import Path
import subprocess
import sys


def main(solver, output):
    output.mkdir(parents=True, exist_ok=True)
    # Dyadic spacings in metres, with one ramp interval on each side. The
    # accumulated positions and their conversion to nm are exactly representable.
    fine_m = 2.0 ** -29
    fine_nm = fine_m * 1e9
    coarse_nm = fine_nm * (9 / 8) ** 2
    layers = {
        "lower": [-6 * fine_nm, -fine_nm],
        "upper": [-fine_nm, 6 * fine_nm],
    }
    structure = output / "stack.json"
    structure.write_text(json.dumps({
        "femtowave_structure": 1,
        "units": "nm",
        "layers": layers,
        "materials": {"lower": {"eps": 2}, "upper": {"eps": 3}},
        "objects": [
            {"name": layer, "shape": "polygon", "material": layer, "layer": layer,
             "vertices": [[-8, -8], [8, -8], [8, 8], [-8, 8]]}
            for layer in layers
        ],
    }), encoding="utf-8")

    args = [
        solver, "--scene", "pbc", "--structure", str(structure),
        "--nx", "8", "--ny", "12", "--dx-nm", "5", "--dy-nm", "10",
        "--pml-thickness", "24", "--src-from-pml", "4", "--src-to-mon", "20",
        "--mon-to-obj", "20", "--height-um", str(16 * fine_m * 1e6),
        "--dz-nm", str(coarse_nm),
    ]
    env = {**os.environ, "FDTD_NU_AXIS_ONLY": "1", "CUDA_VISIBLE_DEVICES": "-1"}
    lateral = []
    for name, options in (("uniform", []), ("graded", ["--dz-fine-nm", str(fine_nm)])):
        result = subprocess.run(
            [*args, *options, "--output-dir", str(output / name)],
            env=env, stdout=subprocess.PIPE, text=True, check=True,
        )
        prefix = "[axis-only] "
        lines = [line.removeprefix(prefix) for line in result.stdout.splitlines()
                 if line.startswith(prefix)]
        if len(lines) != 1:
            raise SystemExit(f"{name}: expected one lateral layout line in:\n{result.stdout}")
        lateral.append(lines[0])
    expected = "Nx=8 dx_nm=5 Ny=12 dy_nm=10"
    if lateral != [expected, expected]:
        raise SystemExit(f"expected {expected} in both runs, got {lateral}")
    print("  ok   --dz-fine-nm preserves uniform x and y spacings and cell counts")

    alignment = ["--require-z-interface-alignment", "1"]
    subprocess.run([
        *args, *alignment, "--dz-fine-nm", str(fine_nm), "--z-grading-ratio", "1.125",
        "--z-fine-pad", "2", "--output-dir", str(output),
    ], env=env, check=True)

    planes = {}
    spacings = set()
    for line in (output / "z_axis.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("# Nz "):
            fields = line.split()[1:]
            layout = dict(zip(fields[::2], map(int, fields[1::2])))
        elif not line.startswith("#"):
            k, dh, _, _, zh = line.split()
            planes[int(k)] = float(zh)
            spacings.add(float(dh))
    if not {fine_nm, coarse_nm} <= spacings:
        raise SystemExit("expected both fine and coarse z intervals")

    first = layout["k_obj_lo"] - 1
    last = layout["k_obj_hi"]
    if last - first != 16:
        raise SystemExit(f"expected 16 object cells, got {last - first}")
    centre = (planes[first] + planes[last]) / 2
    for interface in sorted({z for bounds in layers.values() for z in bounds}):
        k = first + 8 + int(interface / fine_nm)
        actual = planes[k] - centre
        if actual != interface:
            raise SystemExit(f"zH[{k}] is {actual:.17g} nm, expected {interface:.17g} nm")
    print("  ok   graded structure zH planes exactly match all three layer interfaces")

    # Along the interior column, the lower, upper and vacuum IDs are 2, 3
    # and 0. The origin is zH[first + 8]. A shared boundary belongs to
    # the upper (last) object. Check the fill independently of the axis dump.
    origin = first + 8
    rows = (output / "structure_material_column.txt").read_text(encoding="utf-8").splitlines()
    actual = [tuple(map(int, row.split())) for row in rows if not row.startswith("#")]
    expected = []
    for k in range(1, layout["Nz"] + 2):
        offset = k - origin
        e = 2 if -5 <= offset <= -1 else 3 if 0 <= offset <= 6 else 0
        h = 2 if -6 <= offset <= -2 else 3 if -1 <= offset <= 6 else 0
        expected.append((k, e, e, h if k <= layout["Nz"] else -1))
    if len(actual) != len(expected):
        raise SystemExit(f"expected {len(expected)} material planes, got {len(actual)}")
    for row, want in zip(actual, expected):
        if row != want:
            raise SystemExit(f"expected (k, Ex, Ey, Ez) {want}, got {row}")
    print("[OK] STRUCTURE_STAGGER Ex and Ey at zE, Ez at zH, all planes")

    # An even, 2-fine-cell uniform grid represents both outer faces but
    # puts the shared interface halfway between adjacent zH planes.
    coarse_args = args[:-1] + [str(2 * fine_nm)]
    refused = subprocess.run(
        [*coarse_args, *alignment, "--output-dir", str(output / "coarse_refusal")],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    diagnostic = ('structure layer interface is not representable on a zH plane: '
                  'layer "lower" at -1.862645149 nm')
    if refused.returncode == 0 or diagnostic not in refused.stdout:
        raise SystemExit(f"expected coarse interface refusal, got rc {refused.returncode}:\n"
                         f"{refused.stdout}")
    print(f"[OK] STRUCTURE_INTERFACE_REFUSAL {diagnostic}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
