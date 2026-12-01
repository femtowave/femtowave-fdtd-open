#!/usr/bin/env python3
"""Supplemental review of valid spectra without an interior peak; R9 finding."""
import csv
import json
from pathlib import Path
import numpy as np
from step3 import HERE, measure


def review(data):
    rows=[]
    for t in (10,15,20,30):
        for r in (60,75,90,105):
            folder=data/f'sw_t{t}_r{r}'
            try:
                m=measure(folder)
            except ValueError as e:
                if str(e)!='no interior resonance in 500--1000 nm': raise
                # measure() has already checked exit, shape, finiteness and band.
                d=np.loadtxt(folder/'spectra.dat',ndmin=2)
                m=dict(peak_nm=None,peak_A=None,
                       cons=float(np.max(np.abs(1-d[:,1]-d[:,2]-d[:,3]))),
                       shutoff='[SHUTOFF] stopped at step ' in (folder/'log.txt').read_text())
            job=(folder/'job.txt').read_text().strip()
            print(f"[{'OK' if m['cons']<=.001 else 'FAIL'}] SW_output_cons job={job} max_residual={m['cons']:.9g} limit=0.001")
            print(f"[{'OK' if m['shutoff'] else 'FAIL'}] SW_output_shutoff job={job} explicit_stopped={m['shutoff']}")
            rows.append(dict(spacer_nm=t,radius_nm=r,dx_nm=5,**m,job=job,
                             gpu=(folder/'gpu.txt').read_text().strip()))
    with (HERE/'sweep_dx5.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('[VOID] SW_selection original_all_points_resonance_requirement_not_met')
    if not all(m['cons']<=.001 and m['shutoff'] for m in rows):
        raise ValueError('a required conservation or shutoff gate failed')
    eligible=[m for m in rows if m['peak_nm'] is not None and 600<=m['peak_nm']<=900]
    if not eligible: raise ValueError('no eligible resonance')
    chosen=sorted(eligible,key=lambda m:(-m['peak_A'],m['spacer_nm'],m['radius_nm']))[0]
    (HERE/'selected.json').write_text(json.dumps(chosen,indent=2)+'\n')
    print('[OK] SW_task_selection provisional_under_original_protocol '+json.dumps(chosen))
    return rows,chosen


if __name__=='__main__':
    import sys
    review(Path(sys.argv[1]))
