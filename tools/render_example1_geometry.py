"""Regenerate or check the full-size geometry PNG linked from Example 1."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import matplotlib
import numpy as np

from structure_preview import Structure, render


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/01_mie_sphere"
TARGET = "figures/geometry.png"
ORIGIN = "Case d: (0, 0, 0) nm is the sphere and domain centre in all slices"
SIZE = (2700, 864)


def linked_image():
    lines = (EXAMPLE / "README.md").read_text(encoding="utf-8").splitlines()
    link = re.fullmatch(r"\[!\[[^\]]+\]\(([^)]+)\)\]\(([^)]+)\)", lines[4])
    if not link or link.groups() != (TARGET, TARGET):
        raise ValueError("README line 5 must embed and link the geometry PNG")
    return EXAMPLE / link[2]


def check_layout(fig, title, legend):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if fig.canvas.get_width_height() != SIZE:
        raise ValueError("unexpected full-size canvas dimensions")
    if not title.get_text().startswith("Geometry preview:") or ORIGIN not in title.get_text():
        raise ValueError("missing preview title or origin label")
    if [ax.get_title() for ax in fig.axes] != ["xy: z=0 nm", "xz: y=0 nm", "yz: x=0 nm"]:
        raise ValueError("missing centred slice titles")
    entries = legend.get_texts()
    if [entry.get_text() for entry in entries] != ["vacuum: eps=1", "ZnS-like sphere: eps=5.0625"]:
        raise ValueError("missing material legend entries")

    title_box = title.get_window_extent(renderer)
    legend_box = legend.get_window_extent(renderer)
    axes_boxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
    entry_boxes = [entry.get_window_extent(renderer) for entry in entries]
    for box in [title_box, legend_box, *axes_boxes, *entry_boxes]:
        if not (0 < box.x0 < box.x1 < SIZE[0] and 0 < box.y0 < box.y1 < SIZE[1]):
            raise ValueError("a title, axis or legend extends outside the full-size canvas")
    if any(box.y1 >= title_box.y0 or box.y0 <= legend_box.y1 for box in axes_boxes):
        raise ValueError("slice labels overlap the figure title or legend")


def render_case_d(output):
    source = ROOT / "examples/registered/01_mie_sphere/run.sh"
    text = source.read_text(encoding="utf-8")
    declaration, run = text.split("\nrun_d()", 1)
    data = json.loads(declaration.split("zns_json() { cat <<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0])
    sphere, = data["objects"]
    if data["units"] != "nm" or sphere["shape"] != "sphere" or sphere["center"] != [0, 0, 0]:
        raise ValueError("case d must use a sphere at the origin and nanometre units")
    flags = re.search(r"--grid-n (\d+)\s+\\\s+--dx-nm (\d+)", run)
    if flags is None:
        raise ValueError("missing case d grid size or pitch")
    cells, pitch = map(int, flags.groups())
    span = cells * pitch

    structure = Structure(data, "openspace", source.parent, None, None)
    # The input material key is inherited from a template. Use the tutorial's material label.
    structure.labels[1] = structure.labels[1].replace("silicon:", "ZnS-like sphere:", 1)
    args = argparse.Namespace(
        cell=(span, span), z=[-span / 2, span / 2], dx_nm=pitch,
        slices=[("xy", 0), ("xz", 0), ("yz", 0)], origin_label=ORIGIN, out=output,
    )
    with matplotlib.rc_context(matplotlib.rcParamsDefault):
        render(structure, args, check_figure=check_layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the PNG at the README link")
    args = parser.parse_args()
    gate = "example-1-full-size-geometry"
    try:
        target = linked_image()
        expected = BytesIO()
        render_case_d(expected)
        if args.write:
            target.write_bytes(expected.getvalue())
        expected.seek(0)
        with target.open("rb") as actual:
            if not np.array_equal(matplotlib.image.imread(actual), matplotlib.image.imread(expected)):
                raise ValueError("README-linked PNG differs from the verified full-size render")
    except (IndexError, KeyError, OSError, ValueError) as exc:
        print(f"[FAIL] {gate} {exc}")
        return 1
    print(f"[OK] {gate} README line 5, {SIZE[0]} x {SIZE[1]}, title, legend and origin in bounds; exact pixel match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
