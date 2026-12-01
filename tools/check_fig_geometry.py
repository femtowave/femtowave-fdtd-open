"""Check the Example 2 side-view SVG against the registered Example 14 quick run."""

import math
import re
import sys
import xml.etree.ElementTree as ET
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_SCRIPT = ROOT / "examples/registered/14_doped_si_cylinders/run.sh"
FIGURE = ROOT / "examples/02_periodic_cylinders/figures/quick_geometry.svg"
SVG = "{http://www.w3.org/2000/svg}"
EXACT = 0
POSITION_CELLS = 1
NUMBER = r"\d+(?:\.\d+)?"


def capture(pattern, text):
    match = re.search(pattern, text, re.MULTILINE)
    if match is None:
        raise ValueError(f"expected pattern {pattern!r}")
    return match


def registered_geometry():
    script = RUN_SCRIPT.read_text(encoding="utf-8")
    quick = capture(r"^  quick\)\s*\n((?s:.*?))^    ;;", script).group(1)
    run = capture(r"^\s*EXTRA=\"([^\"]*)\"\s+run dx40 (\d+) \$G0 (\d+) \d+ [01] \|\| exit 2$", quick)
    extra, dx_nm, pml = run.groups()
    dx_nm, pml = int(dx_nm), int(pml)
    step = Decimal(dx_nm) / 1000
    geo = capture(r'^GEO="([^"]+)"', script)[1]
    command = capture(r'--scene pbc \$GEO ((?s:.*?))> log\.txt', script)[1]
    if re.search(r"--(?:nx|ny|nz|dz-fine-nm|layout|structure)(?:\s|=)", " ".join((geo, command, extra))):
        raise ValueError("expected the built-in cylinder and default uniform grid")
    for flag, argument in (
        ("dx-nm", "$dx"), ("dy-nm", "$dx"), ("dz-nm", "$dx"), ("pml-thickness", "$pml")
    ):
        capture(rf"--{flag}\s+{re.escape(argument)}(?=\s)", command)

    def dimension(flag):
        return Decimal(capture(rf"--{flag} ({NUMBER})(?:\s|$)", geo)[1])

    def gap(flag):
        count, base_nm = capture(
            rf"--{flag} \$\(\(\s*(\d+)\s*\*\s*(\d+)\s*/\s*\$?dx\s*\)\)", command
        ).groups()
        return int(count) * int(base_nm) // dx_nm

    radius, height, period = (dimension(flag) for flag in ("radius-um", "height-um", "period-um"))
    from_pml, to_mon, to_obj = (gap(flag) for flag in ("src-from-pml", "src-to-mon", "mon-to-obj"))

    # Uniform built-in cylinder layout from derive_geometry in src/scene_pbc.cu.
    # Evaluate the ceiling in the same units and arithmetic order as the solver.
    obj_cells = max(1, math.ceil((2 * (0.5 * float(height) * 1e-6)) / (dx_nm * 1e-9)))
    nx = max(8, int(period / step + Decimal("0.5")))
    k_src = pml + from_pml
    k_ref = k_src + to_mon
    k_obj_lo = k_ref + to_obj + 1
    k_obj_hi = k_obj_lo + obj_cells - 1
    k_trn = k_obj_hi + to_obj
    nz = k_trn + to_mon + 8 + pml
    z0 = Decimal(k_obj_lo + k_obj_hi - 1) / 2

    def z(k):
        # The figure uses the transverse E-node convention from src/grid_axis.hpp.
        return (k - Decimal("0.5") - z0) * step

    return step, pml, nx, nz, radius, height, (z(1), z(nz + 1), z(k_src), z(k_ref), z(k_trn))


def check_figure():
    step, pml, nx, nz, radius, height, (low, high, source, reflection, transmission) = registered_geometry()
    root = ET.parse(FIGURE).getroot()
    if any("transform" in node.attrib for node in root.iter()):
        raise ValueError("this checker expects SVG coordinates without transforms")

    def find(tag, selector):
        matches = root.findall(f".//{SVG}{tag}{selector}")
        if len(matches) != 1:
            raise ValueError(f"expected one SVG {tag}{selector}, found {len(matches)}")
        return matches[0]

    def rect(selector):
        node = find("rect", selector)
        return tuple(Decimal(node.attrib[key]) for key in ("x", "y", "width", "height"))

    # The side view declares its scale in its SVG comment. Use the drawn zero tick.
    scale = Decimal(capture(rf"Side view at ({NUMBER}) px/", FIGURE.read_text(encoding="utf-8"))[1])
    ticks = [node.attrib["d"] for node in root.iter(SVG + "path") if node.get("d", "").startswith("M315 ")]
    if len(ticks) != 1:
        raise ValueError("expected one side-view tick path")
    origin = Decimal(capture(rf"^M315 {NUMBER} H{NUMBER} M315 ({NUMBER}) H{NUMBER} ", ticks[0])[1])

    def z(y):
        return (origin - y) / scale

    def plane(name):
        path = find("path", f"[@id='{name}']").attrib["d"]
        return z(Decimal(capture(rf"^M{NUMBER} ({NUMBER}) H{NUMBER}$", path)[1]))

    dom_x, dom_y, dom_w, dom_h = rect("[@fill='none']")
    _, cpml_hi_y, _, cpml_hi_h = rect("[@id='cpml-high']")
    _, cpml_lo_y, _, cpml_lo_h = rect("[@id='cpml-low']")
    obj_x, obj_y, obj_w, obj_h = rect("[@id='cylinder']")
    origin_marker = find("circle", "[@id='z-origin-marker']")
    origin_label = find("text", "[@id='z-origin-label']")
    checks = [("Origin label", 0, Decimal(origin_label.text or ""), EXACT, "um")]
    for name, expected, actual in (
        ("Domain x extent", nx, dom_w / scale / step),
        ("Domain z extent", nz, dom_h / scale / step),
        ("Low CPML thickness", pml, cpml_lo_h / scale / step),
        ("High CPML thickness", pml, cpml_hi_h / scale / step),
    ):
        checks.append((name, expected, actual, EXACT, "cells"))

    for name, expected, actual in (
        ("Domain low end", low, z(dom_y + dom_h)),
        ("Domain high end", high, z(dom_y)),
        ("Low CPML outer face", low, z(cpml_lo_y + cpml_lo_h)),
        ("Low CPML inner face", low + pml * step, z(cpml_lo_y)),
        ("High CPML outer face", high, z(cpml_hi_y)),
        ("High CPML inner face", high - pml * step, z(cpml_hi_y + cpml_hi_h)),
        ("Source plane", source, plane("source")),
        ("Reflection monitor", reflection, plane("reflection")),
        ("Transmission monitor", transmission, plane("transmission")),
        ("Cylinder low face", -height / 2, z(obj_y + obj_h)),
        ("Cylinder high face", height / 2, z(obj_y)),
        ("Cylinder left edge", -radius, (obj_x - dom_x - dom_w / 2) / scale),
        ("Cylinder right edge", radius, (obj_x + obj_w - dom_x - dom_w / 2) / scale),
        ("Cylinder z centre", 0, z(obj_y + obj_h / 2)),
        ("Origin marker", 0, z(Decimal(origin_marker.attrib["cy"]))),
    ):
        checks.append((name, expected, actual, POSITION_CELLS * step, "um"))

    # Check the visible annotations as well as the drawn rectangles and planes.
    labels = "\n".join(node.text or "" for node in root.iter(SVG + "text")).replace("−", "-")
    signed = rf"[+-]?{NUMBER}"
    cpml_labels = re.findall(rf"^CPML\n({NUMBER}) [µμ]m$", labels, re.MULTILINE)
    if len(cpml_labels) != 2:
        raise ValueError("expected two CPML thickness labels")
    for name, value in zip(("High CPML label", "Low CPML label"), cpml_labels):
        checks.append((name, pml, Decimal(value) / step, EXACT, "cells"))

    for name, pattern, expected in (
        ("Domain low label", rf"^(-{NUMBER})$", low),
        ("Domain high label", rf"^(\+{NUMBER})$", high),
        ("Source label", rf"^Source plane ({signed}) [µμ]m$", source),
        ("Reflection label", rf"^Reflection monitor ({signed}) [µμ]m$", reflection),
        ("Transmission label", rf"^Transmission monitor ({signed}) [µμ]m$", transmission),
        ("Low CPML face label", rf"^Inner CPML face (-{NUMBER}) [µμ]m$", low + pml * step),
        ("High CPML face label", rf"^Inner CPML face (\+{NUMBER}) [µμ]m$", high - pml * step),
        ("Cylinder face label", rf"^z = 0 at centre, faces at ±({NUMBER}) [µμ]m$", height / 2),
    ):
        actual = Decimal(capture(pattern, labels)[1])
        checks.append((name, expected, actual, POSITION_CELLS * step, "um"))

    print(f"Exact cell counts and position tolerance of {POSITION_CELLS} cell ({step} um).")
    failed = False
    for name, expected, actual, tolerance, unit in checks:
        ok = abs(actual - expected) <= tolerance
        failed |= not ok
        print(f"[{'OK' if ok else 'FAIL'}] {name} ({unit}): registered {expected:.6f}, "
              f"SVG {actual:.6f}, tolerance {tolerance:.6f} {unit}")
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(check_figure())
    except (ArithmeticError, KeyError, OSError, ValueError, ET.ParseError) as exc:
        sys.exit(f"[FAIL] Could not check geometry: {exc}")
