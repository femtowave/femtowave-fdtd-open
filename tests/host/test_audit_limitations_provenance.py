#!/usr/bin/env python3
"""Exercise both directions of the limitations provenance CLI check."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "tools/audit_limitations_provenance.py"
PAGE = ROOT / "docs/limitations.md"
GATE = "limitations-provenance-negative"


def check(label, page, old, new, diagnostic):
    if page.count(old) != 1:
        raise ValueError(f"{label}: fixture marker did not occur exactly once")
    with TemporaryDirectory() as directory:
        fixture = Path(directory) / PAGE.name
        fixture.write_text(page.replace(old, new), encoding="utf-8", newline="\n")
        result = subprocess.run(
            [sys.executable, "-B", str(AUDIT), "--page", str(fixture)],
            capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    print(result.stdout + result.stderr, end="")
    print(f"  {label}: exit {result.returncode} (expected 1)")
    return result.returncode == 1 and f"[FAIL] limitations-provenance {diagnostic}" in result.stdout


def main():
    page = PAGE.read_text(encoding="utf-8")
    try:
        heading = "## 3. The 1-D auxiliary incident line's absorbing terminations"
        missing_row = check(
            "number without provenance", page, heading,
            "An unregistered measurement is 123.456%.\n\n" + heading,
            "section 2: missing provenance for passage 'An unregistered measurement is 123.456%.'",
        )
        missing_number = check(
            "provenance without number", page, "about 5.2e-7", "a small amount",
            "section 4: provenance numbers absent: ['5.2e-7']",
        )
    except (OSError, ValueError) as error:
        print(f"[FAIL] {GATE} {error}")
        return 1
    if not (missing_row and missing_number):
        print(f"[FAIL] {GATE} unexpected exit status or diagnostic")
        return 1

    print(f"[OK] {GATE} both fixtures rejected with exit 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
