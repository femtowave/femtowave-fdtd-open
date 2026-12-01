"""Render the landing-page throughput chart (docs/assets/landing-throughput.svg).

Each row is one workload on one machine. The blue bar is the v0 step-by-step update in this repository; the teal bar
is the v1 time-blocking update measured in the same job (v1 preview, not part of this repository).
Sources: v0 values from docs/performance_record.md (OSB1, OTB10, TBF6, TBF8, the plain rows); v1 values are the
time-blocking rows of the same jobs in the project's internal record (OSB1: default T = 3 at --nfreq 500; OTB10:
T = 2 with fused kernels; TBF6 and TBF8: T = 3).
Run: python render_landing_throughput.py [--check]
"""

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("svg")

from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
CHART = HERE / "landing-throughput.svg"

# (workload, hardware, v0 MCUPS, v1 time-blocking MCUPS)
ROWS = [
    ("Periodic Drude cylinder, 40.7 M cells", "1 × GeForce RTX 3060", "4,029.0", "6,848.7"),
    ("Open-space dielectric sphere, 110.6 M cells", "1 × Tesla V100", "5,591", "6,922"),
    ("Periodic Drude cylinder, 40.7 M cells", "1 × Tesla V100", "8,751.7", "11,970.5"),
    ("Periodic Drude cylinder, 40.7 M cells", "2 × Tesla V100", "15,886.2", "20,767.2"),
    ("Periodic Drude cylinder, 40.7 M cells", "4 × Tesla V100", "27,889.6", "32,323.4"),
    ("Periodic Drude cylinder, 140.0 M cells", "4 × Tesla V100", "29,335.5", "38,761.8"),
]
INK, MUTED, BLUE, TEAL = "#172431", "#5b6b7a", "#0072b2", "#2a9d8f"


def num(text):
    return float(text.replace(",", ""))


def render():
    with matplotlib.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "svg.fonttype": "path",
        "svg.hashsalt": "femtowave-landing-throughput",
    }):
        n = len(ROWS)
        fig = Figure(figsize=(6.4, 0.55 + 0.62 * n))
        ax = fig.add_axes((0.02, 0.02, 0.70, 0.83))
        top = max(num(r[3]) for r in ROWS)
        ax.set(xlim=(0, top), ylim=(n - 0.6, -0.5))
        ax.set_axis_off()
        for i, (work, hw, t0, t1) in enumerate(ROWS):
            v0, v1 = num(t0), num(t1)
            ax.text(0, i - 0.30, f"{work}  ·  {hw}", fontsize=10.5, color=INK, va="bottom")
            ax.barh(i - 0.10, v0, height=0.17, color=BLUE)
            ax.barh(i + 0.11, v1, height=0.17, color=TEAL)
            ax.text(v0 + top * 0.01, i - 0.10, t0, fontsize=9.5, color=BLUE, va="center")
            ax.text(v1 + top * 0.01, i + 0.11, f"{t1}  (×{v1 / v0:.2f})", fontsize=9.5, color=TEAL, va="center")
        fig.text(0.02, 0.975, "Whole-loop throughput, fp32 (MCUPS)", fontsize=11.5, color=INK, va="top")
        lx = 0.02
        for colour, label in ((BLUE, "v0 step-by-step (this repository)"), (TEAL, "v1 time blocking (preview)")):
            fig.text(lx, 0.925, "■", fontsize=11, color=colour, va="top")
            fig.text(lx + 0.03, 0.925, label, fontsize=9.5, color=MUTED, va="top")
            lx += 0.46
        out = io.BytesIO()
        fig.savefig(out, format="svg", metadata={"Date": None, "Title": "FDTD throughput"})
        return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    rendered = render()
    if args.check:
        if CHART.read_bytes() != rendered:
            parser.exit(1, "The SVG differs from the rendered output.\n")
        print("Throughput SVG is byte-identical.")
    else:
        CHART.write_bytes(rendered)


if __name__ == "__main__":
    main()
