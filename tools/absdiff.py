#!/usr/bin/env python3
"""Absolute-difference comparator for fdtd_spectra .dat files (accuracy gate, doc 58 section 5 / 5.1).

  absdiff.py cmp  C.dat B.dat TOL     -> max over rows and over every column except lambda of |C - B|; PASS if <= TOL
  absdiff.py null C.dat TOL           -> max over rows and columns (except lambda) of |C|;              PASS if <= TOL
  absdiff.py selftest B.dat TOL       -> the comparator must say FAIL for B vs B+2*TOL and PASS for B vs B, B+0.5*TOL

Exit code: 0 PASS, 1 FAIL, 2 could not judge (missing file, shape mismatch, NaN, lambda grid mismatch).
The ruler is ABSOLUTE on purpose: some columns are residuals (dielectric ABS, all of vacuum), and a
per-column relative difference is undefined on a residual (doc 58 section 5.1). Do not change it here.
"""
import sys, math

def load(p):
    rows = []
    with open(p) as f:
        for l in f:
            if l.startswith('#') or not l.strip():
                continue
            rows.append([float(x) for x in l.split()])
    if not rows:
        raise ValueError(f"{p}: no data rows")
    w = len(rows[0])
    if any(len(r) != w for r in rows) or w < 2:
        raise ValueError(f"{p}: ragged or single-column table")
    return rows

def maxabs_diff(c, b):
    if len(c) != len(b) or len(c[0]) != len(b[0]):
        raise ValueError(f"shape {len(c)}x{len(c[0])} vs {len(b)}x{len(b[0])}")
    worst, where = 0.0, None
    for i, (rc, rb) in enumerate(zip(c, b)):
        if rc[0] != rb[0]:
            raise ValueError(f"lambda grid differs at row {i}: {rc[0]!r} vs {rb[0]!r}")
        for j in range(1, len(rc)):
            d = abs(rc[j] - rb[j])
            if math.isnan(d):
                raise ValueError(f"NaN at row {i} col {j}")
            if d > worst:
                worst, where = d, (i, j)
    return worst, where

def maxabs(c):
    worst, where = 0.0, None
    for i, r in enumerate(c):
        if not math.isfinite(r[0]):   # lambda is not compared in this mode, so check it here
            raise ValueError(f"non-finite lambda at row {i}: {r[0]!r}")
        for j in range(1, len(r)):
            a = abs(r[j])
            if math.isnan(a):
                raise ValueError(f"NaN at row {i} col {j}")
            if a > worst:
                worst, where = a, (i, j)
    return worst, where

def main(a):
    try:
        mode = a[1]
        if mode == 'cmp':
            v, w = maxabs_diff(load(a[2]), load(a[3])); tol = float(a[4])
            ok = v <= tol
            print(f"max|C-B| = {v:.6e} @ {w}  tol {tol:.1e}  -> {'PASS' if ok else 'FAIL'}")
            return 0 if ok else 1
        if mode == 'null':
            v, w = maxabs(load(a[2])); tol = float(a[3])
            ok = v <= tol
            print(f"D_null = max|C| = {v:.6e} @ {w}  tol {tol:.1e}  -> {'PASS' if ok else 'FAIL'}")
            return 0 if ok else 1
        if mode == 'selftest':
            b = load(a[2]); tol = float(a[3])
            def shifted(eps):   # perturb ONE entry (last row, last column): the comparator must find a single bad cell
                c = [r[:] for r in b]; c[-1][-1] += eps; return c
            r0 = maxabs_diff(b, b)[0] <= tol
            r1 = maxabs_diff(shifted(0.5 * tol), b)[0] <= tol
            r2 = maxabs_diff(shifted(2.0 * tol), b)[0] <= tol
            ok = r0 and r1 and (not r2)
            print(f"selftest: B vs B {'PASS' if r0 else 'FAIL'} (want PASS); B+0.5tol {'PASS' if r1 else 'FAIL'} (want PASS); "
                  f"B+2tol {'PASS' if r2 else 'FAIL'} (want FAIL)  -> comparator {'OK' if ok else 'BROKEN'}")
            return 0 if ok else 1
        print(__doc__); return 2
    except (ValueError, IndexError, OSError) as e:
        print(f"CANNOT JUDGE: {e}"); return 2

if __name__ == '__main__':
    sys.exit(main(sys.argv))
