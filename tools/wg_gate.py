#!/usr/bin/env python3
"""wg_gate.py -- judge an output file of `femtowave --scene waveguide` (docs/waveguide.md). Exit 0 pass, 1 fail, 2 cannot judge.

    wg_gate.py FILE [--profile cpu64|gpu32] [--expect-fail W1|W3]

Gates (fixed before the first run of the scene, never loosened), all at the design frequency (rel_freq 0):
  W1 unidirectional:  |P(first plane)| / |A_inc|^2 <= 1e-4            (the first plane lies upstream of the source)
  W2 mode purity:     |a+(k1)|^2 cos(beta/2) / P(k1) in 1 +- 1e-4      (k1: the first plane downstream)
  W3 phase velocity:  beta from the phase of a+(k1) / a+(k2) vs the predicted discrete beta, relative <= 1e-6
  W4 normalisation:   |a+(k1)|^2 / |A_inc|^2 in 1 +- 1e-4
  W5 lossless guide:  | |a+(k2)| / |a+(k1)| - 1 | <= 1e-5               (k2: the last plane downstream)
  gpu32 profile (fp32 GPU builds): W1 1e-4, W2 1e-4, W3 1e-5, W4 1e-4, W5 1e-4.
Reported only: the backward amplitude at k1 (end-CPML reflection) and the W1 quantity at the other frequencies.
--expect-fail G: a reverse test; exit 0 only if gate G fails (and the file can be judged).
"""
import cmath, math, sys

TOL = {'cpu64': dict(W1=1e-4, W2=1e-4, W3=1e-6, W4=1e-4, W5=1e-5),
       'gpu32': dict(W1=1e-4, W2=1e-4, W3=1e-5, W4=1e-4, W5=1e-4)}


def load(fn):
    head, inc, planes = {}, {}, {}
    with open(fn) as fh:
        first = fh.readline()
        if 'femtowave waveguide' not in first:
            raise ValueError('not a waveguide output file')
        for tok in first.split():
            if '=' in tok:
                k, v = tok.split('=', 1)
                head[k] = v
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            p = line.split()
            if p[0] == 'inc':
                inc[float(p[1])] = complex(float(p[2]), float(p[3]))
            elif p[0] == 'plane':
                v = [float(x) for x in p[3:]]
                planes.setdefault(int(p[1]), {})[float(p[2])] = dict(P=v[0], ap=complex(v[1], v[2]), am=complex(v[3], v[4]))
    for k in ('beta', 'cos_half', 'ks'):
        if k not in head:
            raise ValueError('header lacks ' + k)
    return head, inc, planes


def main(a):
    if not a or a[0] in ('-h', '--help'):
        print(__doc__); return 0
    prof = a[a.index('--profile') + 1] if '--profile' in a else 'cpu64'
    expect = a[a.index('--expect-fail') + 1] if '--expect-fail' in a else None
    try:
        head, inc, planes = load(a[0])
        tol = TOL[prof]
        beta = float(head['beta'])
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError('header beta must be finite and strictly positive')
        ch, ks = float(head['cos_half']), int(head['ks'])
        ks_up = sorted(k for k in planes if k < ks); ks_dn = sorted(k for k in planes if k > ks)
        if not ks_up or len(ks_dn) < 2 or 0.0 not in inc:
            raise ValueError('need one plane upstream, two downstream and the design frequency')
        ku, k1, k2 = ks_up[0], ks_dn[0], ks_dn[-1]
        P_inc = abs(inc[0.0]) ** 2
        r = {}
        r['W1'] = abs(planes[ku][0.0]['P']) / P_inc
        ap1, ap2 = planes[k1][0.0]['ap'], planes[k2][0.0]['ap']
        r['W2'] = abs(abs(ap1) ** 2 * ch / planes[k1][0.0]['P'] - 1)
        dphi = cmath.phase(ap1 / ap2); pred = beta * (k2 - k1)
        dphi += 2 * math.pi * round((pred - dphi) / (2 * math.pi))
        r['W3'] = abs(dphi / (k2 - k1) - beta) / beta
        r['W4'] = abs(abs(ap1) ** 2 / P_inc - 1)
        r['W5'] = abs(abs(ap2) / abs(ap1) - 1)
        if not all(math.isfinite(v) for v in r.values()):
            raise ValueError('non-finite result')
    except Exception as e:
        print('CANNOT JUDGE:', e); return 2
    names = {'W1': '|P(upstream)| / P_inc', 'W2': 'mode purity |a+|^2 cos / P - 1', 'W3': 'beta FDTD vs predicted, relative',
             'W4': '|a+|^2 / P_inc - 1', 'W5': '|a+(k2)| / |a+(k1)| - 1'}
    fails = []
    for g in ('W1', 'W2', 'W3', 'W4', 'W5'):
        ok = r[g] <= tol[g]
        fails += [] if ok else [g]
        print('  %s %-4s %-34s %.3e  (tol %g)' % ('ok  ' if ok else 'FAIL', g, names[g], r[g], tol[g]))
    am1 = planes[k1][0.0]['am']
    print('  reported: |a-(k%d)|^2 / |a+|^2 = %.3e (reflection seen downstream)' % (k1, abs(am1) ** 2 / abs(ap1) ** 2))
    for f in sorted(inc):
        if f != 0.0 and f in planes[ku]:
            print('  reported: |P(upstream)| / P_inc at rel_freq %+.3f = %.3e' % (f, abs(planes[ku][f]['P']) / abs(inc[f]) ** 2))
    if expect:
        bit = expect in fails
        print('  reverse test: %s %s' % (expect, 'fails, as it must' if bit else 'did NOT fail'))
        return 0 if bit else 1
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
