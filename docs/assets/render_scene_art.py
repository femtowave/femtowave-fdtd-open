"""Draw four light, schematic scene panels with a shared visual vocabulary."""
from math import asin, cos, hypot, pi, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 400, 260
C30, S30 = sqrt(3) / 2, 0.5
INK = "#24384a"
MUTED = "#516a7e"
EDGE = "#89a9bf"
BEAM = "#d1495b"
OUT = "#2a9d8f"
VIOLET = "#7b6cd9"


def iso(x, y, height, s, ox, oy):
    """Project the pillar lattice. Height is measured toward negative z."""
    return ox + (x - y) * C30 * s, oy + (x + y) * S30 * s - height * s


def pts(seq):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in seq)


def gradient(name, first, last, horizontal=False):
    x, y = ("100%", "0%") if horizontal else ("0%", "100%")
    return (
        f'<linearGradient id="{name}" x2="{x}" y2="{y}">'
        f'<stop stop-color="{first}"/><stop offset="1" stop-color="{last}"/>'
        '</linearGradient>'
    )


def marker(name, color):
    return (
        f'<marker id="{name}" viewBox="0 0 8 8" refX="7.5" refY="4" '
        'markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" '
        'orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 Z" '
        f'fill="{color}"/></marker>'
    )


DEFS = "<defs>" + "".join((
    gradient("bg", "#fcfdff", "#eff5fa"),
    gradient("glassTop", "#ecf6fc", "#d7e9f3"),
    gradient("glassL", "#cfe3ef", "#b8d2e4"),
    gradient("glassR", "#bed7e7", "#a4c4dc"),
    gradient("pillar", "#557699", "#a4bad5", horizontal=True),
    gradient("pillarTop", "#e1ebf5", "#a9c0d8"),
    gradient("si", "#8ca2bb", "#59738f"),
    '<radialGradient id="sphere" cx="34%" cy="28%" r="78%">'
    '<stop stop-color="#fff2ce"/><stop offset=".5" stop-color="#e6b967"/>'
    '<stop offset="1" stop-color="#ab782c"/></radialGradient>',
    '<radialGradient id="mode"><stop stop-color="#2a9d8f" stop-opacity=".4"/>'
    '<stop offset="1" stop-color="#2a9d8f" stop-opacity=".04"/></radialGradient>',
    marker("arr", BEAM), marker("arrO", OUT), marker("arrV", VIOLET),
    marker("axis", MUTED),
)) + "</defs>"


def frame(body, label):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'role="img" aria-label="{label}">{DEFS}'
        f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="6" '
        f'fill="url(#bg)" stroke="#d5e1ea"/>{body}</svg>\n'
    )


def line(a, b, color=MUTED, width=1, marker_id="", attrs=""):
    arrow = f' marker-end="url(#{marker_id})"' if marker_id else ""
    return (
        f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
        f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"{arrow} {attrs}/>'
    )


def polygon(vertices, fill, stroke=EDGE, attrs=""):
    return (
        f'<polygon points="{pts(vertices)}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width=".8" {attrs}/>'
    )


def label(x, y, value, color=INK, size=12, anchor="start", italic=False):
    style = ' font-style="italic"' if italic else ""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" text-anchor="{anchor}" '
        f'font-family="sans-serif" font-size="{size}"{style} stroke="#f6fafd" '
        f'stroke-width="2.6" stroke-linejoin="round" paint-order="stroke">{value}</text>'
    )


def axes(origin, directions):
    b = []
    x, y = origin
    for name, (dx, dy) in directions:
        if name == "y out":
            b.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#f6fafd" stroke="{MUTED}"/>')
            b.append(f'<circle cx="{x}" cy="{y}" r="1.35" fill="{MUTED}"/>')
            b.append(label(x + dx, y + dy, "y", MUTED, 11, "middle", True))
            continue
        tip = x + dx, y + dy
        b.append(line(origin, tip, MUTED, 1, "axis"))
        b.append(label(x + 1.30 * dx, y + 1.28 * dy + 3, name, MUTED, 11, "middle", True))
    return "".join(b)


def slab(x0, x1, y0, y1, z0, z1, s, ox, oy):
    def project(x, y, height):
        return iso(x, y, height, s, ox, oy)

    a, b, c, d = [project(x, y, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    bb, cc, dd = [project(x, y, z0) for x, y in ((x1, y0), (x1, y1), (x0, y1))]
    return (
        polygon((d, c, cc, dd), "url(#glassL)")
        + polygon((b, c, cc, bb), "url(#glassR)")
        + polygon((a, b, c, d), "url(#glassTop)")
    )


def cylinder(x, y, z, r, h, s, ox, oy):
    cx, base = iso(x, y, z, s, ox, oy)
    top = base - h * s
    rx, ry = r * s * sqrt(1.5), r * s * sqrt(0.5)
    return (
        f'<ellipse cx="{cx + 2:.2f}" cy="{base + 1:.2f}" rx="{rx + 2:.2f}" '
        f'ry="{ry + 1:.2f}" fill="{INK}" opacity=".11"/>'
        f'<path d="M{cx - rx:.2f},{top:.2f} V{base:.2f} '
        f'A{rx:.2f},{ry:.2f} 0 0 0 {cx + rx:.2f},{base:.2f} V{top:.2f} Z" '
        'fill="url(#pillar)" stroke="#557699" stroke-width=".6"/>'
        f'<ellipse cx="{cx:.2f}" cy="{top:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" '
        'fill="url(#pillarTop)" stroke="#557699" stroke-width=".7"/>'
    )


def wave(x0, y0, x1, y1, amp, wl, color, width=1.6):
    length = hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    steps = max(2, int(length / 2))
    points = []
    for i in range(steps + 1):
        t = i * length / steps
        a = amp * sin(2 * pi * t / wl)
        points.append((x0 + ux * t - uy * a, y0 + uy * t + ux * a))
    return (
        f'<polyline points="{pts(points)}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def periodic():
    s, ox, oy = 26, 194, 132

    def project(x, y, h=0):
        return iso(x, y, h, s, ox, oy)

    b = [slab(-3.3, 3.3, -3.3, 3.3, -.72, 0, s, ox, oy)]
    cell = [project(x, y) for x, y in ((1.1, -3.3), (3.3, -3.3), (3.3, -1.1), (1.1, -1.1))]
    b.append(polygon(cell, "#ece7fa", VIOLET, 'stroke-dasharray="4 3"'))
    lattice = (-2.2, 0, 2.2)
    for x, y in sorted(((x, y) for x in lattice for y in lattice), key=lambda p: sum(p)):
        b.append(cylinder(x, y, 0, .59, 1.16, s, ox, oy))

    for a, c in (((1.1, -3.58), (3.3, -3.58)), ((3.58, -3.3), (3.58, -1.1))):
        p, q = project(*a), project(*c)
        b.append(line(p, q, VIOLET, 1.2, "arrV", 'marker-start="url(#arrV)"'))
        b.append(label((p[0] + q[0]) / 2 + 8, (p[1] + q[1]) / 2 + 12, "Λ", INK))

    b.extend((
        line((293, 31), (293, 88), BEAM, 2, "arr"),
        label(282, 50, "k", BEAM, 13, "end", True),
        line((305, 40), (332, 55.59), BEAM, 1.6, "arr"),
        label(339, 60, "E", BEAM, 13, italic=True),
        label(240, 205, "glass"),
        axes((46, 205), (("x", (18, 10.39)), ("y", (-18, 10.39)), ("z", (0, 24)))),
    ))
    return frame("".join(b), "Dielectric pillars form a square lattice in x–y. The incident wave "
                 "travels along positive z from air toward the glass, with E along x.")


def oblique():
    cx, cy = 192, 132
    tangential = .24
    normal = sqrt(1 - tangential ** 2)
    period_step = .68
    start = cx - 109 * tangential, cy - 109 * normal
    b = [
        '<rect x="42" y="143" width="316" height="30" rx="2" fill="url(#glassTop)" stroke="#89a9bf"/>',
        label(49, 163, "dielectric layer"),
    ]
    for x in range(64, 330, 43):
        b.append(f'<circle cx="{x}" cy="{cy}" r="11" fill="url(#pillarTop)" stroke="#6688a8" stroke-width=".9"/>')

    b.append(line((cx, 25), (cx, 225), MUTED, .9, attrs='stroke-dasharray="4 4" opacity=".6"'))
    b.append(line(start, (cx, cy), BEAM, 1.8, "arr"))
    b.append(label(start[0] - 6, start[1] - 6, "k", BEAM, 13, "end", True))
    b.append(label(131, 77, "E ⊙", BEAM, 12, "end", True))
    theta = asin(tangential)
    arc_x, arc_y = cx - 51 * sin(theta), cy - 51 * cos(theta)
    b.append(f'<path d="M{arc_x:.2f},{arc_y:.2f} A51,51 0 0 1 {cx},{cy - 51}" fill="none" stroke="{INK}"/>')
    b.append(label(183, 73, "θ", INK, 13, "middle", True))

    for order in (-1, 0, 1):
        kx = tangential + order * period_step
        kz = sqrt(1 - kx * kx)
        color, arrow = (OUT, "arrO") if order == 0 else (VIOLET, "arrV")
        b.append(line((cx, cy), (cx + 104 * kx, cy - 104 * kz), color, 1.65, arrow))

        # A finite layer returns each transmitted order to its exterior direction.
        x_enter = cx + (143 - cy) * kx / kz
        x_exit = x_enter + (173 - 143) * kx / sqrt(1.6 ** 2 - kx ** 2)
        b.append(line((cx, cy), (x_enter, 143), color, 1, attrs='opacity=".55"'))
        b.append(line((x_enter, 143), (x_exit, 173), color, 1, attrs='opacity=".55"'))
        b.append(line((x_exit, 173), (x_exit + 65 * kx, 173 + 65 * kz), color, 1.55, arrow))

    b.extend((
        label(233, 32, "specular", INK, 11),
        label(297, 95, "orders", INK, 11),
        label(56, 113, "x–z section", MUTED, 11),
        axes((52, 208), (("x", (23, 0)), ("z", (0, 22)), ("y out", (-14, 4)))),
    ))
    return frame("".join(b), "Oblique s-polarised incidence in the x–z plane on a lattice of "
                 "lossless dielectric spheres above a finite dielectric layer. The angle is measured "
                 "from the normal. Specular beams and selected propagating orders are shown.")


def scatterer():
    cx, cy, r = 239, 126, 25
    b = [
        '<rect x="23" y="20" width="354" height="220" rx="4" fill="#dce9f3" stroke="#a9c3d6"/>',
        '<rect x="41" y="39" width="318" height="182" rx="1" fill="#fcfdff" stroke="#c3d6e4"/>',
        '<rect x="102" y="61" width="216" height="129" fill="#f5f9fc" stroke="#829bad" '
        'stroke-width="1.25" stroke-dasharray="5 4"/>',
    ]
    for radius, opacity in ((39, .62), (54, .42), (69, .28), (82, .18)):
        b.append(f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="{OUT}" '
                 f'stroke-opacity="{opacity}" stroke-width="1.4"/>')

    for x in (110, 135, 160, 185):
        b.append(line((x, 103), (x, 149), BEAM, 1, attrs='opacity=".23"'))
    b.extend((
        wave(103, cy, 203, cy, 9, 28, BEAM),
        line((112, 166), (174, 166), BEAM, 1.7, "arr"),
        label(181, 170, "k", BEAM, 13, italic=True),
        line((126, 97), (126, 72), BEAM, 1.6, "arr"),
        label(120, 89, "E", BEAM, 13, "end", True),
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="url(#sphere)" stroke="#a87932" stroke-width=".6"/>',
        label(355, 34, "CPML", INK, 11, "end"),
        label(308, 77, "TF/SF", INK, 11, "end"),
        label(338, 210, "scattered field", INK, 11, "end"),
        axes((62, 199), (("x", (0, -22)), ("z", (22, 0)), ("y out", (-14, 4)))),
    ))
    return frame("".join(b), "Open-space x–z section. The incident field travels along positive z "
                 "with E along x inside the total-field region. Scattered fronts extend through "
                 "the dashed TF/SF boundary toward the outer CPML.")


def waveguide():
    def project(x, y, z):
        return 170 + 27 * z - 15 * x, 131 + 8 * z + 8 * x - 23 * y

    def face(z, half_x, half_y):
        return [project(x, y, z) for x, y in (
            (-half_x, half_y), (half_x, half_y), (half_x, -half_y), (-half_x, -half_y)
        )]

    upstream, downstream, launch = -4.1, 6.2, -1.85
    clad_in, clad_out = (face(z, 1.9, 1.35) for z in (upstream, downstream))
    core_in, core_out = (face(z, .78, .39) for z in (upstream, downstream))
    b = [
        polygon(clad_in, "#e6f1f8"),
        polygon((clad_in[2], clad_in[3], clad_out[3], clad_out[2]), "#d8e9f4"),
        polygon((core_in[1], core_out[1], core_out[2], core_in[2]), "url(#si)"),
        polygon((core_in[0], core_out[0], core_out[1], core_in[1]), "#9eb2cb", "#6985a0"),
        polygon(core_out, "#607c99", "#526f8a"),
        polygon((clad_in[0], clad_in[1], clad_out[1], clad_out[0]), "#edf6fb", EDGE, 'fill-opacity=".35"'),
        polygon((clad_in[1], clad_in[2], clad_out[2], clad_out[1]), "#dceef8", EDGE, 'fill-opacity=".36"'),
        polygon(clad_out, "#dceef8", EDGE, 'fill-opacity=".23"'),
    ]

    plane = face(launch, 1.9, 1.35)
    b.append(polygon(plane, "#f9dee4", BEAM, 'fill-opacity=".22" stroke-dasharray="4 3"'))
    mid = project(0, 0, launch)
    mode_profile = [project(1.18 * cos(a * pi / 24), .70 * sin(a * pi / 24), launch) for a in range(48)]
    b.append(polygon(mode_profile, "url(#mode)", OUT, 'stroke-opacity=".62"'))
    b.extend((
        line(project(-.68, 0, launch), project(.68, 0, launch), BEAM, 1.4, "arr"),
        label(mid[0] - 24, mid[1] + 14, "E", BEAM, 12, "end", True),
        line(project(0, 0, launch + .53), project(0, 0, downstream - .35), OUT, 2.3, "arrO"),
        label(271, 145, "k", OUT, 13, italic=True),
        label(64, 55, "mode launch"),
        line((108, 60), plane[0], BEAM, .9),
        label(230, 95, "silica"),
        line((257, 99), project(-1.65, 1.35, 2.7), EDGE),
        label(232, 215, "silicon strip"),
        line((274, 203), project(.78, -.39, 4.8), EDGE),
        axes((64, 201), (("x", (-20, 10.67)), ("y", (0, -23)), ("z", (28, 8.30)))),
    ))
    return frame("".join(b), "A silicon strip is fully embedded in silica. The guided mode is "
                 "launched on an interior x–y plane, has dominant E along x, and propagates "
                 "downstream along positive z.")


def main():
    for name, draw in (("periodic", periodic), ("oblique", oblique),
                       ("scatterer", scatterer), ("waveguide", waveguide)):
        (HERE / f"scene_{name}.svg").write_bytes(draw().encode("utf-8"))


if __name__ == "__main__":
    main()

