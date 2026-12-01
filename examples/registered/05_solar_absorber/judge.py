#!/usr/bin/env python3
"""Fixed Example 5 gates. Prints machine-readable verdicts, never repairs data."""
import argparse
import json
from pathlib import Path
import numpy as np
from reference import reference


def judge(folder):
    folder = Path(folder)
    if (folder / 'exit.txt').read_text().strip() != '0':
        raise ValueError('solver did not exit successfully')
    data = np.loadtxt(folder / 'spectra.dat', ndmin=2)
    if data.shape[0] != 1201 or data.shape[1] < 4 or not np.isfinite(data).all():
        raise ValueError('missing, non-finite or incomplete spectrum')
    # Solver text output rounds frequencies to six significant digits.
    lam = 299792.458 / data[:, 0]
    if abs(lam.min()-400) > .002 or abs(lam.max()-1000) > .002:
        raise ValueError('wrong wavelength window')
    cons = float(np.max(np.abs(1-data[:, 1]-data[:, 2]-data[:, 3])))
    shutoff = '[SHUTOFF] stopped at step ' in (folder / 'log.txt').read_text()
    peak = int(np.argmax(data[:, 3]))
    err = float(np.max(np.abs(data[:, 3]-reference(data[:, 0])[:, 3])))
    metrics = dict(cons=cons, shutoff=shutoff, tmm_error=err,
                   peak_nm=float(lam[peak]), peak_absorption=float(data[peak, 3]))
    (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--stage', choices=['1', '2'], required=True)
    a = ap.parse_args()
    try:
        m = judge(a.folder)
        if a.stage == '1':
            print('OK' if m['tmm_error'] <= .01 else 'FAIL', 'S1_tmm',
                  f"max_abs_error={m['tmm_error']:.9g} tolerance=0.01")
        prefix = 'S'+a.stage
        print('OK' if m['cons'] <= .001 else 'FAIL', prefix+'_cons',
              f"max_residual={m['cons']:.9g} tolerance=0.001")
        print('OK' if m['shutoff'] else 'FAIL', prefix+'_shutoff',
              'explicit_SHUTOFF_stopped='+str(m['shutoff']))
        print('MEASURE', 'peak', f"wavelength_nm={m['peak_nm']:.9g} A={m['peak_absorption']:.9g}")
    except Exception as e:
        for name in (['S1_tmm', 'S1_cons', 'S1_shutoff'] if a.stage == '1'
                     else ['S2_cons', 'S2_shutoff']):
            print('VOID', name, type(e).__name__+':'+str(e).replace(' ', '_'))
        raise SystemExit(2)


if __name__ == '__main__':
    main()
