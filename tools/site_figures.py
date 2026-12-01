#!/usr/bin/env python3
"""site_figures.py -- the four landing-page figures (briefs c2-sitefigs-001/002), 1600 x 1000 px each.

    site_figures.py OUTDIR EX1_SPECTRA_DAT EX2_RUN_DIR EX3_WG_DAT EX4_SWEEP_LOG EX4_QUICK_LOG [EX2_DENSE_DIR]

  EX1_SPECTRA_DAT  fdtd_spectra*.dat of Example 1 case a (columns lambda_nm EXT ABS SCA), or the directory holding
                   exactly one such file. Mie from tools/mie.py as examples/registered/01_mie_sphere/run.sh case a:
                   r = 40 nm, eps = 2.25; the reference line uses run.sh's 300-900 nm, 50 samples; the residual
                   strip evaluates the same analytic Mie at the file's own wavelengths (no interpolation).
  EX2_RUN_DIR      Example 14 quick-run directory; exactly one spectra.dat below it (copy of the pbc scene's
                   adm_unitcell_spectra_complex.dat, 10 columns). Reference examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat,
                   drawn at its own frequency points only (never interpolated).
  EX3_WG_DAT       w0.50_fp32.dat of Example 3 (--scene waveguide), read with tools/wg_gate.load (keys are the
                   relative frequency offset; 0.0 is the design frequency and must be present).
  EX4_SWEEP_LOG    job log with the reference-sweep lines '      s 1.00  J 1.000000000' (61 lines expected).
  EX4_QUICK_LOG    quick-run log (case_d.py): '   pair  N: s ...  J ...' lines and one '   start s0 ...: s ...  J ...  pairs N' line.
  EX2_DENSE_DIR    optional: a second Example 14 run of the same case with --nfreq 201, for the figure only; if given,
                   the femtowave curves of site_ex2.png come from it (and say so in the legend), else from EX2_RUN_DIR.
Writes OUTDIR/site_ex1.png ... site_ex4.png. Exit 0 all written, 2 an input is missing or malformed (nothing drawn).
"""
import glob, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ACC = '#2563eb'                                   # femtowave
ACC3 = ('#2563eb', '#7c3aed', '#059669')          # femtowave R, T, A (and the two downstream planes of Ex3)
REF = '#94a3b8'                                   # reference
INK = '#0f172a'                                   # text
GRID = '#e5e7eb'
LW_FW, LW_REF = 2.0, 1.4
MS, MEW = 4, 1.0

S_STAR = 3.027087                     # registered reference of Example 4 (issue #128; PR #89 G10')
REF14 = os.path.join(ROOT, 'examples', 'registered/14_doped_si_cylinders', 'reference_rcwa_M15.dat')
NUM = r'([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)'
SWEEP = re.compile(r'^(?:\S+Z\s+)?\s*s ' + NUM + r'\s+J ' + NUM + r'\s*$')     # optional runner timestamp
PAIR = re.compile(r'\bpair\s+(\d+): s ' + NUM + r'\s+J ' + NUM + r'\s')
END = re.compile(r'\bstart s0 \S+: s ' + NUM + r'\s+J ' + NUM + r'\s+pairs (\d+)')
EX3_YLIM = (1e-8, 2.0)


def die(msg):
    print('site_figures: ' + msg, file=sys.stderr)
    sys.exit(2)


def table(fn, ncol, what):
    if not os.path.isfile(fn):
        die('%s: file missing: %s' % (what, fn))
    try:
        d = np.loadtxt(fn, comments='#', ndmin=2)
    except Exception as e:
        die('%s: cannot read %s (%s)' % (what, fn, e))
    if d.shape[0] < 2 or d.shape[1] != ncol:
        die('%s: %s has %d rows x %d columns, expected >= 2 rows x %d columns' % (what, fn, d.shape[0], d.shape[1], ncol))
    if not np.all(np.isfinite(d)):
        die('%s: non-finite values in %s' % (what, fn))
    return d


def one(pattern, what):
    hits = sorted(glob.glob(pattern, recursive=True))
    if len(hits) != 1:
        die('%s: expected exactly one match of %s, found %d' % (what, pattern, len(hits)))
    return hits[0]


def text_lines(fn, what):
    if not os.path.isfile(fn):
        die('%s: file missing: %s' % (what, fn))
    with open(fn, errors='replace') as fh:
        return fh.read().splitlines()


def mie_qext(lam):
    try:
        import mie
        Qe, Qs, Qa = mie.mie_spectrum(lam, 40.0, mie._material(['--eps', '2.25'], lam))
    except Exception as e:
        die('ex1: cannot evaluate tools/mie.py (%s)' % e)
    return np.asarray(Qe)


def load_ex1(p):
    if os.path.isdir(p):
        p = one(os.path.join(p, 'fdtd_spectra*.dat'), 'ex1')
    f = table(p, 4, 'ex1')
    f = f[np.argsort(f[:, 0], kind='stable')]
    if not np.all(f[:, 0] > 0):
        die('ex1: non-positive wavelength in %s' % p)
    lam = np.linspace(300.0, 900.0, 50)          # run.sh: mie.py spectrum --r-nm 40 --eps 2.25 --lmin 300 --lmax 900 --n 50
    Qe_ref = mie_qext(lam)
    res = f[:, 1] - mie_qext(f[:, 0])            # same analytic formula at the file's own wavelengths
    if not (np.all(np.isfinite(Qe_ref)) and np.all(np.isfinite(res))):
        die('ex1: non-finite Mie values')
    return f[:, 0], f[:, 1], lam, Qe_ref, res


def spectra(d, what):
    if not os.path.isdir(d):
        die('%s: run directory missing: %s' % (what, d))
    hits = sorted(glob.glob(os.path.join(d, '**', 'spectra.dat'), recursive=True)) or \
        sorted(glob.glob(os.path.join(d, '**', 'adm_unitcell_spectra_complex.dat'), recursive=True))
    if len(hits) != 1:
        die('%s: expected exactly one spectra.dat (or adm_unitcell_spectra_complex.dat) below %s, found %d' % (what, d, len(hits)))
    t = table(hits[0], 10, what)
    return t[np.argsort(t[:, 0], kind='stable')]


def load_ex2(d, dense):
    f = spectra(d, 'ex2')
    fd = spectra(dense, 'ex2 dense') if dense else None
    r = table(REF14, 6, 'ex2 reference')
    fw = fd if fd is not None else f
    lo, hi = r[:, 0].min(), r[:, 0].max()
    if fw[0, 0] > lo + 1e-3 or fw[-1, 0] < hi - 1e-3:
        die('ex2: femtowave frequencies %.3f-%.3f THz do not cover the reference range %.3f-%.3f THz'
            % (fw[0, 0], fw[-1, 0], lo, hi))
    return fw, fd is not None, r


def load_ex3(fn):
    if not os.path.isfile(fn):
        die('ex3: file missing: %s' % fn)
    try:
        import wg_gate
        head, inc, planes = wg_gate.load(fn)
        ks = int(head['ks'])
    except Exception as e:
        die('ex3: cannot read %s (%s)' % (fn, e))
    up = sorted(k for k in planes if k < ks); dn = sorted(k for k in planes if k > ks)
    if len(planes) != 3 or len(up) != 1 or len(dn) != 2:
        die('ex3: expected 1 upstream and 2 downstream planes (source k %d), found planes %s' % (ks, sorted(planes)))
    fr = sorted(inc)
    if len(fr) < 2 or any(sorted(planes[k]) != fr for k in planes):
        die('ex3: the planes do not carry the same %d frequencies as the inc rows' % len(fr))
    if 0.0 not in inc:
        die('ex3: no row at the design frequency (relative offset 0.0) in %s' % fn)
    a_inc = np.array([abs(inc[f]) for f in fr])
    if not np.all(a_inc > 0):
        die('ex3: zero incident amplitude in %s' % fn)
    pw = {k: np.array([abs(planes[k][f]['P']) for f in fr]) / a_inc ** 2 for k in up + dn}
    allv = np.concatenate(list(pw.values()))
    if not np.all(np.isfinite(allv)):
        die('ex3: non-finite values in %s' % fn)
    if allv.min() < EX3_YLIM[0] or allv.max() > EX3_YLIM[1]:
        die('ex3: |P|/P_inc spans %.1e-%.1e, outside the fixed axis %.0e-%g (points would be hidden)'
            % (allv.min(), allv.max(), EX3_YLIM[0], EX3_YLIM[1]))
    return np.array(fr), fr.index(0.0), up[0], dn, pw


def load_ex4(sweep_log, quick_log):
    sw = [m.groups() for m in map(SWEEP.match, text_lines(sweep_log, 'ex4 sweep')) if m]
    if len(sw) != 61:
        die('ex4 sweep: %d lines "s <float>  J <float>" in %s, expected 61' % (len(sw), sweep_log))
    s, J = np.array(sw, dtype=float).T
    if not np.all(np.diff(s) > 0):
        die('ex4 sweep: s is not strictly increasing in %s (two sweeps in one log?)' % sweep_log)
    q = text_lines(quick_log, 'ex4 quick')
    pr = [m.groups() for m in map(PAIR.search, q) if m]
    en = [m.groups() for m in map(END.search, q) if m]
    if not pr or len(en) != 1:
        die('ex4 quick: %d "pair N:" lines and %d "start s0" end lines in %s (need >= 1 and exactly 1)' % (len(pr), len(en), quick_log))
    num = [int(x[0]) for x in pr]
    if num != list(range(1, len(num) + 1)) or int(en[0][2]) != len(num):
        die('ex4 quick: pair numbers %s do not run 1..N with N = the end line\'s pairs %s' % (num, en[0][2]))
    ps = np.array([x[1:] for x in pr], dtype=float)
    end = (float(en[0][0]), float(en[0][1]))
    if not (np.all(np.isfinite(ps)) and np.all(np.isfinite(end)) and np.all(np.isfinite(J))):
        die('ex4: non-finite s or J')
    return s, J, ps, end


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.edgecolor': INK, 'axes.linewidth': 0.6,
        'font.size': 11, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
        'legend.fontsize': 11, 'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.columnspacing': 1.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'xtick.major.size': 3.5, 'ytick.major.size': 3.5, 'xtick.minor.size': 2.0, 'ytick.minor.size': 2.0,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'axes.grid.axis': 'y', 'axes.grid.which': 'major', 'axes.axisbelow': True,
        'grid.color': GRID, 'grid.linewidth': 0.6,
        'lines.markersize': MS, 'lines.markeredgewidth': MEW, 'lines.solid_capstyle': 'round',
        'mathtext.default': 'regular'})
    return plt


def new_fig(plt, **kw):
    return plt.subplots(figsize=(8, 5), constrained_layout=True, **kw)    # 8 x 5 in at dpi 200 -> 1600 x 1000 px


def save(plt, fig, out, name, line):
    fig.savefig(os.path.join(out, name), dpi=200)
    plt.close(fig)
    print('%s: %s' % (name, line))


def legend_above(ax, ncol):
    return ax.legend(ncol=ncol, loc='lower left', bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0)


def number_points(ax, ps, xr):
    """Numbers 1..n beside the optimiser points: points closer than 2 % of the x-range (consecutive in s) form a
    cluster of which only the first and the last visited are numbered; labels alternate above/below in s order."""
    order = np.argsort(ps[:, 0], kind='stable')
    clusters = [[order[0]]]
    for i in order[1:]:
        if ps[i, 0] - ps[clusters[-1][-1], 0] < 0.02 * xr:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    shown = set()
    for c in clusters:
        shown.update((min(c), max(c)))
    shown = sorted(shown, key=lambda i: (ps[i, 0], i))
    for k, i in enumerate(shown):
        up = k % 2 == 0
        ax.annotate(str(i + 1), (ps[i, 0], ps[i, 1]), xytext=(0, 7 if up else -7), textcoords='offset points',
                    ha='center', va='bottom' if up else 'top', fontsize=11, color=ACC)
    return len(shown)


def main(a):
    if len(a) not in (6, 7):
        print(__doc__); return 2
    out = a[0]
    dense = a[6] if len(a) == 7 else None
    e1 = load_ex1(a[1]); e2 = load_ex2(a[2], dense); e3 = load_ex3(a[3]); e4 = load_ex4(a[4], a[5])
    plt = style()
    from matplotlib.ticker import MaxNLocator
    os.makedirs(out, exist_ok=True)

    # Ex1: Q_ext femtowave line over the Mie reference line; residual strip below (3:1)
    lf, qf, lam, Qe_ref, res = e1
    rmax = float(np.max(np.abs(res)))
    fig, (ax, ar) = new_fig(plt, nrows=2, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    ax.plot(lam, Qe_ref, '-', color=REF, lw=LW_REF, zorder=2, label='Mie (analytic)')
    ax.plot(lf, qf, '-', color=ACC, lw=LW_FW, zorder=3, label='femtowave')
    ax.set_ylabel(r'extinction efficiency $Q_{ext}$')
    ax.legend(loc='upper right')
    ar.axhline(0.0, color=REF, lw=0.6, zorder=1)
    ar.plot(lf, res, '-', color=ACC, lw=1.0, zorder=2, label=r'max $|\Delta Q_{ext}|$ = %.1e' % rmax)
    lim = 1.25 * rmax if rmax > 0 else 1.0
    ar.set_ylim(-lim, lim)
    ar.yaxis.set_major_locator(MaxNLocator(nbins=3, symmetric=True))
    ar.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
    ar.set_ylabel(r'$\Delta Q_{ext}$' + '\n(FDTD \u2212 Mie)', fontsize=11)
    ar.set_xlabel('wavelength (nm)')
    ar.legend(loc='best', handlelength=1.2)
    fig.align_ylabels((ax, ar))
    save(plt, fig, out, 'site_ex1.png', '%d femtowave points, %d Mie points, max |Q_ext(FDTD) - Q_ext(Mie)| = %.1e'
         % (len(lf), len(lam), rmax))

    # Ex2: femtowave R, T, A as lines; RCWA as hollow grey markers at its own frequencies (never interpolated)
    fw, is_dense, r = e2
    fig, ax = new_fig(plt)
    tag = ', dense run (%d freq.)' % len(fw) if is_dense else ' (%d freq.)' % len(fw)
    for c, name, col in ((1, 'R', ACC3[0]), (2, 'T', ACC3[1]), (3, 'A', ACC3[2])):
        ax.plot(fw[:, 0], fw[:, c], '-', color=col, lw=LW_FW, zorder=2, label='femtowave ' + name + tag)
    for c, name, mk in ((1, 'R', 'o'), (2, 'T', 's'), (3, 'A', '^')):
        ax.plot(r[:, 0], r[:, c], ls='none', marker=mk, ms=MS, mfc='white', mec=REF, mew=MEW, zorder=3,
                label='RCWA %s (%d freq.)' % (name, len(r)))
    ax.set_xlim(r[:, 0].min(), r[:, 0].max())
    ax.set_xlabel('frequency (THz)'); ax.set_ylabel('R, T, A (fraction of incident power)')
    legend_above(ax, 2)
    save(plt, fig, out, 'site_ex2.png', '%d femtowave frequencies (%s), %d RCWA frequencies'
         % (len(fw), 'EX2_DENSE_DIR' if is_dense else 'EX2_RUN_DIR', len(r)))

    # Ex3: |P|/P_inc at the three planes vs frequency offset (sparse -> markers)
    fr, i0, ku, dn, pw = e3
    x = 100.0 * fr
    fig, ax = new_fig(plt)
    ax.plot(x, pw[dn[0]], '-', color=ACC3[0], lw=LW_FW, marker='o', ms=MS, mew=MEW, zorder=3,
            label='k = %d (downstream)' % dn[0])
    ax.plot(x, pw[dn[1]], '--', color=ACC3[1], lw=LW_FW, marker='s', ms=MS, mfc='white', mew=MEW, zorder=4,
            label='k = %d (downstream)' % dn[1])
    ax.plot(x, pw[ku], '-', color=REF, lw=LW_REF, marker='o', ms=MS, mew=MEW, zorder=2,
            label='k = %d (upstream)' % ku)
    ax.set_yscale('log'); ax.set_ylim(*EX3_YLIM)
    ax.set_xticks(x); ax.set_xticklabels(['%g' % v for v in x])
    v0 = pw[ku][i0]
    ax.annotate('upstream at design: %.1e' % v0, xy=(x[i0], v0), xytext=(26, 0), textcoords='offset points',
                ha='left', va='center', fontsize=11, color=INK,
                arrowprops=dict(arrowstyle='-|>', color=REF, lw=0.8, mutation_scale=8, shrinkA=2, shrinkB=4))
    ax.set_xlabel('frequency offset from design (%)'); ax.set_ylabel(r'$|P|\,/\,P_{inc}$ (power ratio)')
    legend_above(ax, 3)
    save(plt, fig, out, 'site_ex3.png', '%d frequencies x 3 planes, upstream |P|/P_inc at design = %.1e' % (len(fr), v0))

    # Ex4: reference sweep line, optimiser path with numbered points, end star, s* line
    s, J, ps, end = e4
    fig, ax = new_fig(plt)
    xs = np.concatenate([s, ps[:, 0], [end[0]]]); ys = np.concatenate([J, ps[:, 1], [end[1]]])
    xr = xs.max() - xs.min(); yr = ys.max() - ys.min()
    ax.axvline(S_STAR, color=REF, lw=0.8, ls='--', zorder=1)
    ax.text(S_STAR, 1.0, 's* = %.3f' % S_STAR, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
            fontsize=11, color=INK)
    ax.plot(s, J, '-', color=REF, lw=LW_REF, zorder=2, label='reference sweep (%d runs)' % len(s))
    ax.plot(ps[:, 0], ps[:, 1], ':', color=ACC, lw=1.0, marker='o', ms=MS, mew=MEW, zorder=3,
            label='optimiser, %d forward/adjoint pairs' % len(ps))
    ax.plot([end[0]], [end[1]], ls='none', marker='*', ms=11, color=ACC, mec='white', mew=0.6, zorder=4,
            label='end point')
    nshown = number_points(ax, ps, xr)
    if yr > 0:
        ax.set_ylim(ys.min() - 0.05 * yr, ys.max() + 0.12 * yr)     # headroom for the numbers above the peak
    ax.set_xlabel('relative permittivity s (dimensionless)'); ax.set_ylabel('J = patch power / empty-box power')
    ax.legend(loc='upper left')
    save(plt, fig, out, 'site_ex4.png', '%d sweep points, %d optimiser points (%d numbered), end s = %.6g'
         % (len(s), len(ps), nshown, end[0]))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
