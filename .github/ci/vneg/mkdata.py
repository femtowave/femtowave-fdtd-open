#!/usr/bin/env python3
"""Synthetic inputs for .github/ci/verifier_negative.sh (the negative tests of the comparison tools).

  mkdata.py mutate KIND IN OUT [COL] [AMOUNT]   write a damaged (or intact) copy of the table IN
      ident     byte-for-byte copy                       empty     zero bytes
      header    only the '#' lines                       nan/inf   column COL of the middle data row -> nan / inf
      nanf      first column of the middle row -> nan     freq      first column of the middle row -> the next row's value
      frqnoise  first column of the middle row + one unit in its 6th significant digit (the print precision)
      rows      last data row dropped                    col       one extra column on every data row
      ragged    one extra column on the middle row only  tol       column COL of the middle row + AMOUNT
    Only the line that is damaged is rewritten; every other line keeps its exact bytes.
  mkdata.py tmmspec OUT [PERT]    PBC spectra (20-40 THz, 500 rows, 6 significant digits) of the tools/tmm_gate.py slab,
                                  R and T from tools/analytic_tmm.py, plus PERT*sin(...) on R and T
  mkdata.py o4file OUT            pbc-oblique output (s, 30 deg, one layer) whose R, T are o4gate.py's own discrete TMM
"""
import sys, os, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', '..', 'tools')


def split(lines):
    data = [i for i, l in enumerate(lines) if l.strip() and not l.lstrip().startswith('#')]
    return data


def six_digit_noise(tok):
    """one unit in the 6th significant digit (the print precision of the spectra files), printed with %.6g"""
    v = float(tok)
    return '%.6g' % (v + 10.0 ** (math.floor(math.log10(abs(v))) - 5))


def mutate(kind, src, dst, col=1, amount=0.0):
    with open(src) as f:
        lines = f.read().split('\n')
    trail = lines and lines[-1] == ''
    if trail:
        lines = lines[:-1]
    d = split(lines)
    if not d and kind not in ('ident', 'empty', 'header'):
        raise SystemExit('mkdata: no data rows in %s' % src)
    m = d[len(d) // 2] if d else None

    def setcol(i, c, val):
        t = lines[i].split()
        t[c] = val
        lines[i] = ' '.join(t)

    if kind == 'ident':
        pass
    elif kind == 'empty':
        open(dst, 'w').close(); return
    elif kind == 'header':
        lines = [l for l in lines if l.lstrip().startswith('#')] or ['# header only']
    elif kind in ('nan', 'inf'):
        setcol(m, col, kind)
    elif kind == 'nanf':
        setcol(m, 0, 'nan')
    elif kind == 'freq':
        nxt = d[d.index(m) + 1]
        setcol(m, 0, lines[nxt].split()[0])
    elif kind == 'frqnoise':
        setcol(m, 0, six_digit_noise(lines[m].split()[0]))
    elif kind == 'rows':
        del lines[d[-1]]
    elif kind == 'col':
        for i in d:
            lines[i] = lines[i] + ' 0.5'
    elif kind == 'ragged':
        lines[m] = lines[m] + ' 0.5'
    elif kind == 'tol':
        t = lines[m].split()
        setcol(m, col, repr(float(t[col]) + amount))
    else:
        raise SystemExit('mkdata: unknown kind ' + kind)
    with open(dst, 'w') as f:
        f.write('\n'.join(lines) + ('\n' if trail else ''))


def tmmspec(dst, pert=0.0):
    sys.path.insert(0, TOOLS)
    from analytic_tmm import drude_eps, tmm_slab
    fthz = np.linspace(20.0, 40.0, 500)
    f = fthz * 1e12
    R, T, A = tmm_slab(f, drude_eps(f, 11.68, 8.569993e13, 1.887530e13), 2.4e-6)
    p = pert * np.sin(np.linspace(0.0, 7.0, len(f)))
    R = R + p; T = T + p
    with open(dst, 'w') as o:
        o.write('# freq_thz R_P T_P A_P r_re r_im t_re t_im phi_r_rad phi_t_rad\n')
        for i in range(len(f)):
            r = math.sqrt(max(R[i], 0.0)); t = math.sqrt(max(T[i], 0.0))
            o.write('%g %g %g %g %g %g %g %g %g %g\n' % (fthz[i], R[i], T[i], 1 - R[i] - T[i], r, 0.0, t, 0.0, 0.0, 0.0))


def o4file(dst):
    # o4gate.py runs its command line at import; take only its discrete-lattice TMM function (the part before load()).
    ns = {}
    exec(open(os.path.join(TOOLS, 'o4gate.py')).read().split('\ndef load')[0], ns)
    rt = ns['rt']
    layers = [(199.5, 224.5, 2.25)]
    S, lref, deg = 0.5, 20.0, 30.0
    kp = math.sin(math.radians(deg)) * 2 * math.pi / lref
    om = np.linspace(2 * math.pi / 40.0, 2 * math.pi / 12.0, 41)
    with open(dst, 'w') as o:
        o.write('# femtowave pbc-oblique  kx=%.10f ky=%.10f  pol=s  S=%.4f  grid 2x2x400  steps 16000  dx_nm=10\n' % (kp, 0.0, S))
        o.write('# omega  lambda_cells  lambda_nm  theta_vac_deg(-1=evanescent)  R  T  R+T  S_inc\n')
        for w in om:
            R, T = rt('s', layers, w, kp, S)
            sn = kp / w
            th = math.degrees(math.asin(sn)) if sn <= 1 else -1.0
            o.write('%.12e %.10f %.10f %.6f %.12e %.12e %.12e %.6e\n' % (w, 2 * math.pi / w, 20 * math.pi / w, th, R, T, R + T, 1.0))


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'mutate':
        mutate(a[2], a[3], a[4], int(a[5]) if len(a) > 5 and a[5] else 1, float(a[6]) if len(a) > 6 and a[6] else 0.0)
    elif a[1] == 'tmmspec':
        tmmspec(a[2], float(a[3]) if len(a) > 3 else 0.0)
    elif a[1] == 'o4file':
        o4file(a[2])
    else:
        print(__doc__); sys.exit(2)
