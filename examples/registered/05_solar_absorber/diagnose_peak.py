#!/usr/bin/env python3
"""POST-HOC diagnostic: distinguish the band-edge maximum from an interior resonance.

This does not replace or rewrite the pre-registered global-maximum gate.
It applies the requested 5 nm / 0.02 thresholds to the strongest sampled
strict local maximum inside the band. It is not a newly registered gate.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data', type=Path)
    a = ap.parse_args()
    result = {'status':'post-hoc; not a registered gate', 'cases':{}}
    for dx in ('10', '5', '2.5'):
        d = np.loadtxt(a.data/('s2_dx'+dx)/'spectra.dat', ndmin=2)
        if not np.isfinite(d).all():
            raise ValueError('non-finite spectrum')
        y = d[:, 3]
        peaks = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0]+1
        if not len(peaks):
            raise ValueError('no interior peak')
        i = peaks[np.argmax(y[peaks])]
        result['cases'][dx] = {'wavelength_nm':float(299792.458/d[i, 0]), 'absorption':float(y[i])}
    m, f = result['cases']['5'], result['cases']['2.5']
    shift = abs(m['wavelength_nm']-f['wavelength_nm'])
    change = abs(m['absorption']-f['absorption'])
    result.update(shift_nm=shift, absorption_change=change,
                  passes_requested_thresholds=bool(shift <= 5 and change <= .02))
    (a.data/'posthoc_resonance.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(('[OK]' if result['passes_requested_thresholds'] else '[FAIL]')+
          f' POSTHOC_resonance_mesh shift_nm={shift:.9g} limit_nm=5 peak_change={change:.9g} limit_A=0.02')
    print('DIAGNOSTIC ONLY: original global-maximum verdict unchanged; publication convergence not established')


if __name__ == '__main__':
    main()
