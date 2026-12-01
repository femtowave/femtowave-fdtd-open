#!/usr/bin/env python3
"""Draw the four "What it simulates" scene illustrations for the landing page.

The panels are schematic art, not data: no number in them comes from a run.
Run from anywhere; writes docs/assets/scene_{periodic,oblique,scatterer,waveguide}.svg.
"""
from math import cos, sin, radians, pi
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 400, 260
C30, S30 = cos(radians(30)), sin(radians(30))


def iso(x, y, z, s=1.0, ox=200, oy=150):
    return ox + (x - y) * C30 * s, oy + (x + y) * S30 * s - z * s


def pts(seq):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in seq)


DEFS = """
<defs>
  <radialGradient id="bg" cx="50%" cy="38%" r="75%">
    <stop offset="0" stop-color="#1b2f5c"/><stop offset=".55" stop-color="#0c1733"/><stop offset="1" stop-color="#050a19"/>
  </radialGradient>
  <linearGradient id="slabTop" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#9fc4e8" stop-opacity=".55"/><stop offset="1" stop-color="#4b79b4" stop-opacity=".35"/>
  </linearGradient>
  <linearGradient id="slabL" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#3f6aa3" stop-opacity=".55"/><stop offset="1" stop-color="#16294f" stop-opacity=".6"/>
  </linearGradient>
  <linearGradient id="slabR" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#2c4f82" stop-opacity=".6"/><stop offset="1" stop-color="#0f1d3b" stop-opacity=".7"/>
  </linearGradient>
  <linearGradient id="gold" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#7a4a0c"/><stop offset=".35" stop-color="#f6cf6a"/><stop offset=".55" stop-color="#fff2c2"/>
    <stop offset=".75" stop-color="#d79a2b"/><stop offset="1" stop-color="#5e3707"/>
  </linearGradient>
  <radialGradient id="goldTop" cx="40%" cy="40%" r="70%">
    <stop offset="0" stop-color="#fff4cc"/><stop offset=".6" stop-color="#e8b44a"/><stop offset="1" stop-color="#a86d16"/>
  </radialGradient>
  <linearGradient id="si" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#2a3550"/><stop offset=".4" stop-color="#7d8db3"/><stop offset=".6" stop-color="#c3cde6"/><stop offset="1" stop-color="#232c44"/>
  </linearGradient>
  <radialGradient id="sphere" cx="36%" cy="32%" r="70%">
    <stop offset="0" stop-color="#fff7d6"/><stop offset=".25" stop-color="#f7c95a"/><stop offset=".7" stop-color="#b9761a"/><stop offset="1" stop-color="#4d2c05"/>
  </radialGradient>
  <radialGradient id="halo" cx="50%" cy="50%" r="50%">
    <stop offset="0" stop-color="#ffb347" stop-opacity=".0"/><stop offset=".45" stop-color="#ff8c42" stop-opacity=".55"/>
    <stop offset=".7" stop-color="#ff4f8b" stop-opacity=".25"/><stop offset="1" stop-color="#7b5cff" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="beam" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#5ef2ff" stop-opacity="0"/><stop offset=".5" stop-color="#5ef2ff" stop-opacity=".75"/><stop offset="1" stop-color="#bafcff" stop-opacity=".95"/>
  </linearGradient>
  <linearGradient id="beamH" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#5ef2ff" stop-opacity="0"/><stop offset=".6" stop-color="#5ef2ff" stop-opacity=".7"/><stop offset="1" stop-color="#d6feff" stop-opacity="1"/>
  </linearGradient>
  <linearGradient id="mode" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#ff3d6e" stop-opacity="0"/><stop offset=".3" stop-color="#ff3d6e" stop-opacity=".9"/><stop offset="1" stop-color="#ffd166"/>
  </linearGradient>
  <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="4"/></filter>
  <filter id="glowS" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="1.6"/></filter>
</defs>"""


def stars(seed):
    out, a = [], seed
    for _ in range(18):
        a = (a * 1103515245 + 12345) % 2**31
        x = a % W
        a = (a * 1103515245 + 12345) % 2**31
        y = a % H
        a = (a * 1103515245 + 12345) % 2**31
        r = 0.4 + (a % 10) / 14
        out.append(f'<circle cx="{x}" cy="{y}" r="{r:.2f}" fill="#cfe3ff" opacity="{0.25 + (a % 7) / 14:.2f}"/>')
    return "".join(out)


def slab(x0, x1, y0, y1, z0, z1, s, ox, oy):
    top = [iso(x0, y0, z1, s, ox, oy), iso(x1, y0, z1, s, ox, oy), iso(x1, y1, z1, s, ox, oy), iso(x0, y1, z1, s, ox, oy)]
    left = [iso(x0, y1, z1, s, ox, oy), iso(x1, y1, z1, s, ox, oy), iso(x1, y1, z0, s, ox, oy), iso(x0, y1, z0, s, ox, oy)]
    right = [iso(x1, y0, z1, s, ox, oy), iso(x1, y1, z1, s, ox, oy), iso(x1, y1, z0, s, ox, oy), iso(x1, y0, z0, s, ox, oy)]
    return (f'<polygon points="{pts(left)}" fill="url(#slabL)" stroke="#8fb8e6" stroke-opacity=".35" stroke-width=".6"/>'
            f'<polygon points="{pts(right)}" fill="url(#slabR)" stroke="#8fb8e6" stroke-opacity=".35" stroke-width=".6"/>'
            f'<polygon points="{pts(top)}" fill="url(#slabTop)" stroke="#bfe0ff" stroke-opacity=".5" stroke-width=".6"/>')


def pillar(x, y, z, r, h, s, ox, oy, body="url(#gold)", top="url(#goldTop)"):
    cx, cyb = iso(x, y, z, s, ox, oy)
    _, cyt = iso(x, y, z + h, s, ox, oy)
    rx, ry = r * s * 1.22, r * s * 0.71
    return (f'<path d="M{cx - rx:.1f},{cyt:.1f} L{cx - rx:.1f},{cyb:.1f} A{rx:.1f},{ry:.1f} 0 0 0 {cx + rx:.1f},{cyb:.1f} '
            f'L{cx + rx:.1f},{cyt:.1f} Z" fill="{body}"/>'
            f'<ellipse cx="{cx:.1f}" cy="{cyt:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{top}"/>')


def frame(body, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{label}">'
            f'{DEFS}<rect width="{W}" height="{H}" rx="6" fill="url(#bg)"/>{body}</svg>\n')


def periodic():
    s, ox, oy = 26, 200, 128
    b = [stars(7), slab(-3.2, 3.2, -3.2, 3.2, -0.7, 0, s, ox, oy)]
    # unit-cell outline on the top face, centre cell highlighted
    cell = [iso(1, -3, 0, s, ox, oy), iso(3, -3, 0, s, ox, oy), iso(3, -1, 0, s, ox, oy), iso(1, -1, 0, s, ox, oy)]
    b.append(f'<polygon points="{pts(cell)}" fill="#5ef2ff" fill-opacity=".14" stroke="#5ef2ff" stroke-width="1.2" stroke-dasharray="4 3"/>')
    order = sorted([(i, j) for i in (-2, 0, 2) for j in (-2, 0, 2)], key=lambda p: p[0] + p[1])
    tx, ty = iso(2, -2, 1.5, s, ox, oy)
    gx, gy = iso(2, -2, 0, s, ox, oy)
    b.append(f'<ellipse cx="{gx:.1f}" cy="{gy:.1f}" rx="48" ry="26" fill="#5ef2ff" opacity=".3" filter="url(#glow)"/>')
    for i, j in order:
        b.append(pillar(i, j, 0, 0.55, 1.5, s, ox, oy))
        if (i, j) == (2, -2):
            # incident beam from above onto the centre cell
            b.append(f'<polygon points="{tx - 34:.1f},0 {tx + 34:.1f},0 {tx + 16:.1f},{ty:.1f} {tx - 16:.1f},{ty:.1f}" fill="url(#beam)" opacity=".55" filter="url(#glow)"/>')
            b.append(f'<rect x="{tx - 4:.1f}" y="0" width="8" height="{ty:.1f}" fill="url(#beam)"/>')
            b.append(f'<ellipse cx="{tx:.1f}" cy="{ty:.1f}" rx="20" ry="10" fill="#d6feff" opacity=".8" filter="url(#glowS)"/>')
    return frame("".join(b), "Artistic view of a periodic array of gold pillars on a glass slab; a light beam falls on the "
                 "highlighted unit cell, which repeats with Bloch-periodic boundaries.")


def oblique():
    s, ox, oy = 24, 205, 150
    b = [stars(11), slab(-3.6, 3.6, -2.4, 2.4, -0.8, 0, s, ox, oy)]
    for k in range(-3, 4):
        x = k * 1.0
        f = [iso(x - 0.3, -2.4, 0.45, s, ox, oy), iso(x + 0.3, -2.4, 0.45, s, ox, oy), iso(x + 0.3, 2.4, 0.45, s, ox, oy), iso(x - 0.3, 2.4, 0.45, s, ox, oy)]
        side = [iso(x + 0.3, -2.4, 0.45, s, ox, oy), iso(x + 0.3, 2.4, 0.45, s, ox, oy), iso(x + 0.3, 2.4, 0, s, ox, oy), iso(x + 0.3, -2.4, 0, s, ox, oy)]
        front = [iso(x - 0.3, 2.4, 0.45, s, ox, oy), iso(x + 0.3, 2.4, 0.45, s, ox, oy), iso(x + 0.3, 2.4, 0, s, ox, oy), iso(x - 0.3, 2.4, 0, s, ox, oy)]
        b.append(f'<polygon points="{pts(side)}" fill="#3b4a6e"/><polygon points="{pts(front)}" fill="url(#si)"/>'
                 f'<polygon points="{pts(f)}" fill="#aeb9d8"/>')
    hx, hy = iso(0, 0, 0.45, s, ox, oy)
    sx, sy = 52, 18
    b.append(f'<line x1="{sx}" y1="{sy}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="#5ef2ff" stroke-width="16" stroke-opacity=".35" filter="url(#glow)"/>')
    b.append(f'<line x1="{sx}" y1="{sy}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="#bafcff" stroke-width="3"/>')
    # wavefronts across the incident beam
    dx, dy = hx - sx, hy - sy
    L = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / L, dy / L
    for t in (0.25, 0.4, 0.55, 0.7):
        px, py = sx + dx * t, sy + dy * t
        b.append(f'<line x1="{px - uy * 14:.1f}" y1="{py + ux * 14:.1f}" x2="{px + uy * 14:.1f}" y2="{py - ux * 14:.1f}" '
                 f'stroke="#9ff7ff" stroke-width="1.2" stroke-opacity=".8"/>')
    # specular and diffracted orders
    for ang, col, op in ((-38, "#5ef2ff", .9), (-62, "#b49cff", .6), (-14, "#ff7eb6", .55)):
        ex, ey = hx + 150 * cos(radians(ang)), hy + 150 * sin(radians(ang))
        b.append(f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{col}" stroke-width="7" stroke-opacity="{op * .4:.2f}" filter="url(#glow)"/>')
        b.append(f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{col}" stroke-width="1.6" stroke-opacity="{op}"/>')
    # surface normal
    b.append(f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{hx:.1f}" y2="18" stroke="#cfe3ff" stroke-opacity=".5" stroke-dasharray="3 4"/>')
    b.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="9" fill="#ffffff" opacity=".7" filter="url(#glow)"/>')
    return frame("".join(b), "Artistic view of a light beam striking a silicon grating at an oblique angle; the reflected "
                 "specular beam and diffraction orders fan out above the surface.")


def scatterer():
    b = [stars(23)]
    cx, cy, r = 222, 132, 34
    # absorbing boundary and TF/SF box, drawn as faint frames
    b.append('<rect x="18" y="16" width="364" height="228" rx="4" fill="none" stroke="#7b5cff" stroke-opacity=".35" stroke-width="5"/>')
    b.append('<rect x="92" y="52" width="260" height="160" fill="none" stroke="#9ff7ff" stroke-opacity=".55" stroke-dasharray="5 4"/>')
    # scattered-field rings
    for k, op in ((1, .5), (2, .35), (3, .22), (4, .12)):
        b.append(f'<circle cx="{cx}" cy="{cy}" r="{r + 16 * k}" fill="none" stroke="#ff8c42" stroke-opacity="{op}" stroke-width="2.2"/>')
    b.append(f'<circle cx="{cx}" cy="{cy}" r="{r + 30}" fill="url(#halo)" filter="url(#glow)"/>')
    # incident plane wave: a glowing sinusoid with wavefronts
    path = "M" + " L".join(f"{x:.1f},{cy + 18 * sin((x - 40) / 22 * pi):.1f}" for x in range(40, 186, 3))
    b.append(f'<path d="{path}" fill="none" stroke="#5ef2ff" stroke-width="7" stroke-opacity=".35" filter="url(#glow)"/>')
    b.append(f'<path d="{path}" fill="none" stroke="#bafcff" stroke-width="2"/>')
    for x in (62, 106, 150):
        b.append(f'<line x1="{x}" y1="{cy - 40}" x2="{x}" y2="{cy + 40}" stroke="#9ff7ff" stroke-opacity=".35" stroke-width="1.2"/>')
    b.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="url(#sphere)"/>')
    b.append(f'<ellipse cx="{cx - 11}" cy="{cy - 13}" rx="10" ry="6" fill="#ffffff" opacity=".55" filter="url(#glowS)"/>')
    return frame("".join(b), "Artistic view of a plane wave meeting a gold nanosphere in open space; scattered rings spread "
                 "inside a dashed total-field/scattered-field box and an absorbing outer layer.")


def waveguide():
    s, ox, oy = 25, 200, 140
    b = [stars(31), slab(-4.2, 4.2, -2.2, 2.2, -0.9, 0, s, ox, oy)]
    y0, y1, h = -0.45, 0.45, 0.55
    x0, x1 = -4.2, 4.2
    top = [iso(x0, y0, h, s, ox, oy), iso(x1, y0, h, s, ox, oy), iso(x1, y1, h, s, ox, oy), iso(x0, y1, h, s, ox, oy)]
    side = [iso(x0, y1, h, s, ox, oy), iso(x1, y1, h, s, ox, oy), iso(x1, y1, 0, s, ox, oy), iso(x0, y1, 0, s, ox, oy)]
    end = [iso(x1, y0, h, s, ox, oy), iso(x1, y1, h, s, ox, oy), iso(x1, y1, 0, s, ox, oy), iso(x1, y0, 0, s, ox, oy)]
    a, c = iso(x0 + 0.6, 0, h * 0.5, s, ox, oy), iso(x1, 0, h * 0.5, s, ox, oy)
    b.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{c[0]:.1f}" y2="{c[1]:.1f}" stroke="url(#mode)" stroke-width="26" stroke-opacity=".55" filter="url(#glow)"/>')
    b.append(f'<polygon points="{pts(side)}" fill="url(#si)"/><polygon points="{pts(end)}" fill="#3b4a6e"/>'
             f'<polygon points="{pts(top)}" fill="#b8c4e2"/>')
    b.append(f'<line x1="{a[0]:.1f}" y1="{a[1] - 6:.1f}" x2="{c[0]:.1f}" y2="{c[1] - 6:.1f}" stroke="url(#mode)" stroke-width="3.2"/>')
    # mode profile glowing at the output facet
    e = iso(x1, 0, h * 0.5, s, ox, oy)
    b.append(f'<ellipse cx="{e[0] + 4:.1f}" cy="{e[1]:.1f}" rx="13" ry="18" fill="#ffd166" opacity=".55" filter="url(#glow)"/>')
    b.append(f'<ellipse cx="{e[0] + 4:.1f}" cy="{e[1]:.1f}" rx="5" ry="7" fill="#fff4cc"/>')
    return frame("".join(b), "Artistic view of a silicon strip waveguide (in the scene the strip is embedded in silica); a guided mode glows along the strip "
                 "and leaves the end facet as a bright spot.")


def main():
    for name, fn in (("periodic", periodic), ("oblique", oblique), ("scatterer", scatterer), ("waveguide", waveguide)):
        (HERE / f"scene_{name}.svg").write_text(fn(), encoding="utf-8")


if __name__ == "__main__":
    main()
