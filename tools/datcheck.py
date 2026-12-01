#!/usr/bin/env python3
"""datcheck.py FILE... -- is each file a usable numeric table? Used by the bit-identity verifiers before they compare.

A bit-identity check alone passes two identical broken files (two empty outputs, two NaN spectra): identical is not
the same as valid. Each FILE must exist and hold at least one data row ('#' lines and blank lines are skipped), every
data row the same number (>= 2) of columns, every entry a finite number.
Exit 0: all valid (prints nothing). Exit 1: prints one line per invalid file, 'invalid: <file>: <reason>'.
"""
import math, sys


def check(p):
    try:
        f = open(p)
    except OSError as e:
        return 'cannot read (%s)' % e.strerror
    n = w = 0
    with f:
        for ln, l in enumerate(f, 1):
            if not l.strip() or l.lstrip().startswith('#'):
                continue
            t = l.split()
            if n == 0:
                w = len(t)
                if w < 2:
                    return 'line %d: %d column(s), need at least 2' % (ln, w)
            elif len(t) != w:
                return 'line %d: %d columns, the first data row has %d' % (ln, len(t), w)
            for x in t:
                try:
                    v = float(x)
                except ValueError:
                    return 'line %d: not a number: %r' % (ln, x)
                if not math.isfinite(v):
                    return 'line %d: non-finite value %r' % (ln, x)
            n += 1
    return None if n else 'no data rows (empty or header only)'


bad = 0
for p in sys.argv[1:]:
    r = check(p)
    if r:
        print('invalid: %s: %s' % (p, r)); bad = 1
sys.exit(bad if len(sys.argv) > 1 else 2)
