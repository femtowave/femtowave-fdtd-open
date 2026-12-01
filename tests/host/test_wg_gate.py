#!/usr/bin/env python3
"""Exercise W3 beta validation through the waveguide gate CLI."""

import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


GATE = Path(__file__).resolve().parents[2] / 'tools' / 'wg_gate.py'


def write_fixture(path, beta, last_real=1, last_imag=0):
    path.write_text(
        f'# femtowave waveguide beta={beta} cos_half=0.9987502603949663 ks=50\n'
        'inc 0 1 0\n'
        'plane 20 0 0 0 0 0 0\n'
        'plane 80 0 0.9987502603949663 1 0 0 0\n'
        f'plane 90 0 0.9987502603949663 {last_real} {last_imag} 0 0\n',
        encoding='ascii',
    )


def check(path, profile, expected, marker, *options):
    result = subprocess.run(
        [sys.executable, str(GATE), str(path), '--profile', profile, *options],
        capture_output=True, text=True,
    )
    label = ' '.join((path.name, profile, *options))
    line = next((line.strip() for line in result.stdout.splitlines() if marker in line), '')
    passed = result.returncode == expected and bool(line)
    if passed:
        print(f'[OK] {label} exit {result.returncode}: {line}')
    else:
        print(f'[FAIL] {label} exit {result.returncode}, expected {expected} and {marker!r}')
        print(result.stdout + result.stderr, end='')
    return passed


def main():
    results = []
    diagnostic = 'CANNOT JUDGE: header beta must be finite and strictly positive'
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bad, good, zero = (root / name for name in ('bad_beta.dat', 'positive_phase.dat', 'zero_phase.dat'))
        write_fixture(bad, -0.1)
        write_fixture(good, 0.1, math.cos(1), -math.sin(1))
        write_fixture(zero, 0.1)
        for profile in ('cpu64', 'gpu32'):
            results.append(check(bad, profile, 2, diagnostic))
            results.append(check(bad, profile, 2, diagnostic, '--expect-fail', 'W3'))
            results.append(check(good, profile, 0, 'ok   W3'))
            results.append(check(zero, profile, 1, 'FAIL W3'))
            results.append(check(zero, profile, 0, 'reverse test: W3 fails, as it must', '--expect-fail', 'W3'))
        for beta in ('0', 'nan', 'inf'):
            invalid = root / f'beta_{beta}.dat'
            write_fixture(invalid, beta)
            results.append(check(invalid, 'cpu64', 2, diagnostic))
    return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
