"""Render the landing-page throughput chart from the input README."""

import argparse
import io
from pathlib import Path
import re

import matplotlib

matplotlib.use("svg")

from matplotlib.figure import Figure


ROW = re.compile(
    r"^\| (?P<gpu>\d+ × [^|]+?) \| "
    r".*?\[(?P<job>[^\]]+)\]\(docs/performance_record\.md#[^)]+\)"
    r".*?\| \*\*(?P<mcups>[\d,.]+) MCUPS\*\* \|$",
    re.MULTILINE,
)
HERE = Path(__file__).resolve().parent
CHART = HERE / "landing-throughput.svg"


def read_measurements(source):
    # The public README preserves the displayed precision and full GPU labels.
    # See docs/performance_record.md, sections OSB1, OTB10, TBF6 and TBF8.
    rows = ROW.findall((source / "README.md").read_text(encoding="utf-8"))
    if not rows:
        raise ValueError("The source README has no matching throughput rows.")
    return rows


def render(rows):
    # Numeric constants below specify drawing geometry and typography only.
    ink = "#172431"
    blue = "#0072b2"

    with matplotlib.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "svg.fonttype": "path",
        "svg.hashsalt": "femtowave-landing-throughput",
    }):
        fig = Figure(figsize=(4.8, 0.42 + 0.53 * len(rows)))
        ax = fig.add_axes((0.02, 0.02, 0.96, 0.81))
        values = [float(label.replace(",", "")) for _, _, label in rows]
        ax.barh(range(len(rows)), values, height=0.24, color=blue)
        ax.set(xlim=(0, max(values)), ylim=(len(rows) - 0.69, -0.76))
        ax.axvline(0, color=ink, linewidth=0.6)
        ax.set_axis_off()

        for row, (gpu, job, displayed) in enumerate(rows):
            y = row - 0.22
            ax.text(0, y, gpu, fontsize=12.2, color=ink, va="bottom")
            ax.text(
                0.76, y, job, transform=ax.get_yaxis_transform(),
                fontsize=10.6, color="#475664", ha="right", va="bottom",
            )
            ax.text(
                1, y, displayed, transform=ax.get_yaxis_transform(),
                fontsize=12.2, fontweight="medium", color=ink, ha="right", va="bottom",
            )

        fig.text(0.02, 0.95, "Whole-loop throughput", fontsize=12.2, color=ink, va="top")
        fig.text(0.98, 0.95, "MCUPS", fontsize=10.6, color="#475664", ha="right", va="top")
        output = io.BytesIO()
        fig.savefig(output, format="svg", metadata={"Date": None, "Title": "Plain FDTD throughput"})
        return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Root of the public input tree")
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    rendered = render(read_measurements(args.source))
    if args.check:
        if CHART.read_bytes() != rendered:
            parser.exit(1, "The SVG differs from the rendered output.\n")
        print("Throughput SVG is byte-identical.")
    else:
        CHART.write_bytes(rendered)


if __name__ == "__main__":
    main()
