#!/usr/bin/env python3
"""CPU test (stdlib + numpy): the oblique-incidence comparison evaluates the reference at each row's own angle.

pbc-oblique keeps k_par fixed, so sin(theta) = k_par / omega changes from row to row. Synthetic output files in the
scene's format (header line, metadata lines, column line, rows) with known per-row angles are fed to
tools/o4gate.py dtmm, and tools/tmm.py compare, through their command lines:
  1. R, T computed at each row's own (omega, k_par)                  -> must pass (exit 0) at 1e-7
  2. R, T computed at the fixed nominal angle for every row           -> must fail (exit 1); and a fixed-angle
     comparison of the correct file would be off by > 1e-3 (the per-row angle matters at the example's scale)
  3. angle column replaced by the nominal angle                       -> cannot judge (exit 2)
  4. rows are selected by their own angle: corrupting rows above THMAX changes nothing, one row below fails
  5. evanescent rows (k_par > omega, marked -1, R = T = nan) are never judged; a wrong marking is refused
  6. polarisation: header pol=s compared as p -> exit 2; without pol= in the header, s data vs p -> exit 1
  7. tools/tmm.py (normal incidence) refuses a pbc-oblique file (exit 2)
  8. at 1e-4, clean two-row input passes, a corrupt +30 deg row fails, and a corrupt -30 deg row cannot be judged
  9. the angle cutoff is inclusive, and light-line rounding permits only a physical angle or the -1 sentinel
  10. the same two-row inputs exercise pair (both operands) and cons with the same exit codes
Exit 0 when every case behaves as stated."""
import os, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from o4gate import rt

LAY = [(199.5, 224.5, 2.25)]
LARG = ['199.5,224.5,2.25']
S = 0.5


def omegas(lmin=40.0, lmax=100.0, nf=31):
    return np.array([2*np.pi/lmax + (2*np.pi/lmin - 2*np.pi/lmax)*f/(nf - 1) for f in range(nf)])


def write(path, deg, lref, pol, rows_rt, theta=None, pol_in_header=True, lmin=40.0, lmax=100.0):
    """A file in the pbc-oblique output format; rows_rt(w, kp) -> (R, T); theta: override of the angle column."""
    kp = np.sin(np.radians(deg))*2*np.pi/lref
    om = omegas(lmin, lmax)
    with open(path, 'w') as f:
        f.write("# femtowave pbc-oblique  kx=%.10f ky=%.10f  %sS=%.4f  grid 2x2x400  steps 16000  dx_nm=1\n"
                % (kp, 0.0, ('pol=%s  ' % pol) if pol_in_header else '', S))
        f.write("# k_par=%.10f per cell (fixed; set by deg=%g at lref=%g cells; phi=0 deg from +x towards +y, solver frame)\n" % (kp, deg, lref))
        f.write("# per-row angle: sin(theta_vac) = k_par / omega (cell units, c = 1); theta_vac_deg = -1 where k_par > omega (evanescent in vacuum)\n")
        f.write("# pol=%s: synthetic\n" % pol)
        f.write("# omega  lambda_cells  lambda_nm  theta_vac_deg(-1=evanescent)  R  T  R+T  S_inc\n")
        for i, w in enumerate(om):
            sn = kp / w
            th = np.degrees(np.arcsin(sn)) if sn <= 1 else -1.0
            if theta is not None: th = theta(i, th)
            R, T = rows_rt(w, kp) if sn <= 1 else (np.nan, np.nan)
            f.write("%.12e %.10f %.10f %.6f %.12e %.12e %.12e %.6e\n" % (w, 2*np.pi/w, 2*np.pi/w, th, R, T, R + T, 1.0))
    return kp, om


def run(*args):
    p = subprocess.run([sys.executable] + list(args), capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def gate(path, pol, thmax, tol=1e-7):
    return run(os.path.join(HERE, 'o4gate.py'), 'dtmm', path, pol, str(thmax), str(tol), *LARG)


fails = 0
def expect(name, got, want, out=''):
    global fails
    ok = got == want
    fails += not ok
    print('  %-6s %-78s rc %s (want %s)%s' % ('[OK]' if ok else '[FAIL]', name, got, want, '' if ok else '  | ' + out))


with tempfile.TemporaryDirectory() as tmp:
    P = lambda n: os.path.join(tmp, n)
    per_row = lambda pol: (lambda w, kp: rt(pol, LAY, w, kp, S))
    # 1. correct per-row file
    kp, om = write(P('ok_s.dat'), 30, 60, 's', per_row('s'))
    rc, out = gate(P('ok_s.dat'), 's', 50); expect('1 per-row R,T (s, 30 deg at lref 60) pass at 1e-7', rc, 0, out)
    write(P('ok_p.dat'), 30, 60, 'p', per_row('p'))
    rc, out = gate(P('ok_p.dat'), 'p', 50); expect('1 per-row R,T (p) pass at 1e-7', rc, 0, out)
    th_rows = np.degrees(np.arcsin(kp/om))
    print('     per-row angles in the synthetic file: %.2f .. %.2f deg (nominal 30)' % (th_rows.min(), th_rows.max()))
    # 2. R, T at the fixed nominal angle for every row (k_par_row = sin(30) omega): the per-row gate must fail
    fixed = lambda pol: (lambda w, kp_: rt(pol, LAY, w, np.sin(np.radians(30))*w, S))
    write(P('fixed_s.dat'), 30, 60, 's', fixed('s'))
    rc, out = gate(P('fixed_s.dat'), 's', 50, 1e-4); expect('2 R,T at the fixed nominal angle fail the per-row gate (tol 1e-4)', rc, 1, out)
    d = np.loadtxt(P('ok_s.dat')); sel = (d[:, 3] >= 0) & (d[:, 3] <= 50)
    Rf = np.array([rt('s', LAY, w, np.sin(np.radians(30))*w, S) for w in d[sel, 0]])
    dfix = max(np.abs(d[sel, 4] - Rf[:, 0]).max(), np.abs(d[sel, 5] - Rf[:, 1]).max())
    expect('2 a fixed-angle comparison of the correct file is off by > 1e-3 (%.2e)' % dfix, int(dfix > 1e-3), 1)
    # 3. angle column = nominal angle for every row
    write(P('nominal_col.dat'), 30, 60, 's', per_row('s'), theta=lambda i, th: 30.0)
    rc, out = gate(P('nominal_col.dat'), 's', 50); expect('3 angle column = nominal 30 deg is refused', rc, 2, out)
    # 4. selection by the row's own angle
    thmax = 35.0
    above = lambda w, kp_: (lambda R, T: (R + 0.1, T) if np.degrees(np.arcsin(kp_/w)) > thmax else (R, T))(*rt('s', LAY, w, kp_, S))
    write(P('above.dat'), 30, 60, 's', above)
    rc, out = gate(P('above.dat'), 's', thmax); nsel = int((th_rows <= thmax).sum())
    expect('4 rows above THMAX corrupted: still pass', rc, 0, out)
    expect('4 judged row count = rows with own angle <= %g (%d)' % (thmax, nsel), int(('over %d freqs' % nsel) in out), 1, out)
    wlast = om[th_rows <= thmax].min()      # the largest angle still judged
    one = lambda w, kp_: (lambda R, T: (R + 1e-6, T) if w == wlast else (R, T))(*rt('s', LAY, w, kp_, S))
    write(P('one.dat'), 30, 60, 's', one)
    rc, out = gate(P('one.dat'), 's', thmax, 1e-7); expect('4 one judged row off by 1e-6: fail at 1e-7', rc, 1, out)
    # 5. evanescent rows: 60 deg at lref 60 puts the long-wavelength end beyond the light line
    kp6, om6 = write(P('evan.dat'), 60, 60, 's', per_row('s'))
    nev = int((kp6/om6 > 1).sum())
    rc, out = gate(P('evan.dat'), 's', 80); expect('5 %d evanescent rows (-1, R = T = nan) are skipped' % nev, rc, 0 if nev > 0 else -1, out)
    write(P('evan_bad.dat'), 60, 60, 's', per_row('s'), theta=lambda i, th: 90.0 if th == -1.0 else th)
    rc, out = gate(P('evan_bad.dat'), 's', 80); expect('5 evanescent rows marked 90 deg instead of -1 are refused', rc, 2, out)
    # 6. polarisation
    rc, out = gate(P('ok_s.dat'), 'p', 50); expect('6 header pol=s compared as p is refused', rc, 2, out)
    write(P('nopol_s.dat'), 30, 60, 's', per_row('s'), pol_in_header=False)
    rc, out = gate(P('nopol_s.dat'), 'p', 50, 1e-4); expect('6 no pol in header: s data vs p reference fails', rc, 1, out)
    rc, out = gate(P('nopol_s.dat'), 's', 50); expect('6 no pol in header: s data vs s reference passes', rc, 0, out)
    # 7. the normal-incidence tool refuses an oblique file
    rc, out = run(os.path.join(HERE, 'tmm.py'), 'compare', P('ok_s.dat'), '--d-um', '1', '--eps', '2.25', '--tol', '1')
    expect('7 tmm.py compare refuses a pbc-oblique file', rc, 2, out)

    # 8. issue #267: changing only the angle's sign must not hide a corrupt judged row.
    clean = []
    for w in (0.09, 0.10):
        R, T = rt('s', LAY, w, 0.05, S)
        clean.append([w, 2*np.pi/w, 0, np.degrees(np.arcsin(0.05/w)), R, T, R + T, 1])
    clean = np.array(clean)
    corrupt = clean.copy()
    corrupt[1, [4, 6]] += 0.1
    flipped = corrupt.copy()
    flipped[1, 3] *= -1
    header = '# pbc-oblique kx=0.05 ky=0 S=0.5 pol=s'
    for name, rows, want, detail in (
        ('clean', clean, 0, 'over 2 freqs'),
        ('positive', corrupt, 1, 'over 2 freqs'),
        ('negative', flipped, 2, 'CANNOT JUDGE: angle column'),
    ):
        path = P(name + '.dat')
        np.savetxt(path, rows, fmt='%.12e', header=header, comments='')
        rc, out = gate(path, 's', 50, 1e-4)
        expect('8 ' + name, rc, want, out)
        expect('8 ' + name + ' reports ' + detail, int(detail in out), 1, out)
        print('     ' + out)

    # 9. the positive corrupt row is still judged exactly at the cutoff.
    rc, out = gate(P('positive.dat'), 's', 30, 1e-4)
    expect('9 the +30 degree row fails at THMAX=30', rc, 1, out)
    expect('9 the cutoff includes exactly one row', int('over 1 freqs' in out), 1, out)

    # A rounded header can put a grazing row just above the vacuum light line.
    w_edge = 0.05 / (1 + 0.5e-6)
    for theta, want in ((-1, 0), (90, 0), (-90, 2), (45, 2)):
        edge_row = [w_edge, 2*np.pi/w_edge, 0, theta, np.nan, np.nan, np.nan, 1]
        path = P('edge.dat')
        np.savetxt(path, np.vstack((clean, edge_row)), fmt='%.12e', header=header, comments='')
        rc, out = gate(path, 's', 50, 1e-4)
        expect('9 light-line row marked %g degrees' % theta, rc, want, out)

    # 10. The signed angle is validated in each input, including pair's second file.
    # Use a non-axis-aligned header with the same k_par for the clean comparison file.
    off_axis = P('off_axis.dat')
    np.savetxt(off_axis, clean, fmt='%.12e',
               header='# pbc-oblique kx=0.03 ky=0.04 S=0.5 pol=s', comments='')
    tool = os.path.join(HERE, 'o4gate.py')
    for name, want, detail in (
        ('clean', 0, 'over 2 freqs'),
        ('positive', 1, 'over 2 freqs'),
        ('negative', 2, 'CANNOT JUDGE: angle column'),
    ):
        path = P(name + '.dat')
        for case, args in (
            ('cons', ('cons', path)),
            ('pair first', ('pair', path, off_axis)),
            ('pair second', ('pair', off_axis, path)),
        ):
            rc, out = run(tool, *args, '50', '0.0001')
            label = '10 ' + case + ' ' + name
            expect(label, rc, want, out)
            expect(label + ' reports ' + detail, int(detail in out), 1, out)

print('o4gate per-row angle test: %s' % ('passed' if fails == 0 else '%d FAILED' % fails))
sys.exit(1 if fails else 0)
