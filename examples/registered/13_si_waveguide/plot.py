#!/usr/bin/env python3
"""plot.py -- example 13: forward mode power |a+|^2 / |A_inc|^2 at every monitor plane against the
relative frequency, one panel per output file. Requires Matplotlib.

    plot.py FILE [FILE ...] --out PNG
"""
import os, sys

def main(a):
    if '--out' not in a:
        print(__doc__); return 2
    out = a[a.index('--out') + 1]; files = [x for x in a if x not in ('--out', out)]
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f'Cannot write {out}. Use a Python environment with NumPy and Matplotlib ({exc}).', file=sys.stderr)
        return 2
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools'))
    import wg_gate
    fig, ax = plt.subplots(1, len(files), figsize=(5.5 * len(files), 4), squeeze=False)
    for p, fn in zip(ax[0], files):
        head, inc, planes = wg_gate.load(fn)
        for k in sorted(planes):
            fr = sorted(planes[k]); pin = [abs(inc[f]) ** 2 for f in fr]
            p.plot(fr, [abs(planes[k][f]['ap']) ** 2 / q for f, q in zip(fr, pin)], 'o-', label='a+ plane %d' % k)

        p.set_xlabel('frequency / design frequency - 1'); p.set_ylabel('|a+|^2 / |A_inc|^2')
        p.set_title('%s  n_eff %.5f' % (os.path.basename(fn), float(head['n_eff']))); p.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=120); print('plot:', out); return 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
