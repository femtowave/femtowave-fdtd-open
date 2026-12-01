"""Compare retained CPU/GPU NTFF run folders using the frozen trial gates."""
from pathlib import Path
import re
import numpy as np


# The magnitude and all four components are printed with %.8e. Each can
# contribute up to 5e-9 relative rounding error to the norm comparison.
CUT_MAGNITUDE_RTOL = 1e-8


def load(folder,angles=None,nfreq=None,quadrature=None):
    folder=Path(folder)
    if (folder/'rc.txt').read_text().strip()!='0':raise ValueError('nonzero rc')
    txt=(folder/'run.txt').read_text()
    if re.search(r'(?<![A-Za-z_])(nan|inf)(?![A-Za-z_])',txt,re.I):raise ValueError('nonfinite log')
    records=[line for line in txt.splitlines() if line.startswith(('FF ','QUAD_'))]
    rows=[line.split() for line in records if line.startswith('FF ')]
    if any(len(row) != 8 for row in rows):
        raise ValueError('cut row shape')
    cuts=np.array([[float(x) for x in row[2:]] for row in rows])
    planes=[row[1] for row in rows]
    if not np.isfinite(cuts).all():
        raise ValueError('nonfinite cut values')
    if set(planes) - {'E', 'H'}:
        raise ValueError('unexpected cut plane (expected E or H)')
    for plane in ('E', 'H'):
        if plane not in planes:
            raise ValueError(f'missing {plane} cut')
    for plane in ('E', 'H'):
        directions = [row[0] for label, row in zip(planes, cuts) if label == plane]
        if angles is not None and len(directions) != angles:
            raise ValueError(f'{plane} cut row count: expected {angles}, got {len(directions)}')
        if len(set(directions)) != len(directions):
            raise ValueError(f'duplicate angle in {plane} cut')

    # hypot avoids squaring very large or very small printed components.
    magnitudes = np.hypot(np.hypot(cuts[:, 2], cuts[:, 3]),
                          np.hypot(cuts[:, 4], cuts[:, 5]))
    consistent = np.isfinite(magnitudes) & (cuts[:, 1] >= 0)
    consistent &= np.isclose(cuts[:, 1], magnitudes, rtol=CUT_MAGNITUDE_RTOL, atol=0)
    if not consistent.all():
        i = np.flatnonzero(~consistent)[0]
        raise ValueError(f'cut magnitude mismatch in {planes[i]} cut at angle {cuts[i, 0]:g}')

    q = [line.split() for line in records if line.startswith('QUAD_QSCA ')]
    if len(q) != 1 or len(q[0]) != 4:
        raise ValueError('expected one QUAD_QSCA record with two dimensions and Qsca')
    if any(re.fullmatch(r'[0-9]+', dim) is None or int(dim) <= 0 for dim in q[0][1:3]):
        raise ValueError('quadrature dimensions must be positive integers')
    dims = tuple(int(dim) for dim in q[0][1:3])
    if quadrature is not None and dims != quadrature:
        raise ValueError(f'quadrature dimensions differ from prescribed {quadrature}: got {dims}')
    qsca = float(q[0][3])
    if not np.isfinite(qsca):
        raise ValueError('nonfinite quadrature Qsca')
    files=list(folder.rglob('fdtd_spectra*.dat'))
    if len(files)!=1:raise ValueError('spectrum count')
    spectrum=np.loadtxt(files[0])
    if spectrum.ndim!=2 or spectrum.shape[1]!=4 or not np.isfinite(spectrum).all():raise ValueError('spectrum shape/finiteness')
    if nfreq is not None and spectrum.shape[0]!=nfreq:raise ValueError('spectrum rows')
    times=re.findall(r'\[NTFF-TIME\] backend=\S+ wall_s=(\S+)',txt)
    memory=re.findall(r'device workspace (\d+) bytes',txt)
    wall=float((folder/'wall_s.txt').read_text().strip())
    if not np.isfinite(wall) or wall<=0:raise ValueError('wall time')
    return dict(cuts=cuts,planes=planes,magnitudes=magnitudes,quadrature=dims,qsca=qsca,
                records='\n'.join(records),
                spectrum=files[0].read_bytes(),wall=wall,
                ntff_time=float(times[0]) if times else None,
                workspace=int(memory[0]) if memory else 0,
                gpu='[NTFF-GPU] ZGEMM:' in txt)


def compare(a,b):
    if a['planes']!=b['planes'] or not np.array_equal(a['cuts'][:,0],b['cuts'][:,0]):raise ValueError('directions')
    if a['quadrature'] != b['quadrature']:
        raise ValueError(f'quadrature dimensions differ between runs: {a["quadrature"]} vs {b["quadrature"]}')
    u,v=a['cuts'],b['cuts']
    ca=np.column_stack((u[:,2]+1j*u[:,3],u[:,4]+1j*u[:,5]))
    cb=np.column_stack((v[:,2]+1j*v[:,3],v[:,4]+1j*v[:,5]))
    scale=max(float(np.max(a['magnitudes'])),1e-300)
    err=float(np.max(np.abs(cb-ca))/scale)
    active=np.abs(ca)>1e-6*scale
    phase=float(np.max(np.abs(np.angle(cb[active]*np.conj(ca[active]))))) if active.any() else 0.
    qerr=abs(a['qsca']-b['qsca'])/max(1.,abs(a['qsca']))
    exact=a['spectrum']==b['spectrum']
    ok=exact and err<=1e-7 and phase<=1e-6 and qerr<=1e-8
    return dict(passed=ok,exact_spectrum=exact,complex_error=err,phase_rad=phase,qsca_error=qerr)


def main():
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cpu',type=Path)
    parser.add_argument('gpu',type=Path)
    parser.add_argument('--angles',type=int,required=True)
    parser.add_argument('--frequencies',type=int,required=True)
    parser.add_argument('--quadrature', type=int, nargs=2, metavar=('NTH', 'NPH'),
                        help='require these polar and azimuthal quadrature dimensions in both runs')
    args=parser.parse_args()
    quadrature = tuple(args.quadrature) if args.quadrature is not None else None
    if quadrature is not None and min(quadrature) <= 0:
        parser.error('--quadrature dimensions must be positive integers')
    runs = []
    for folder in (args.cpu, args.gpu):
        try:
            runs.append(load(folder, args.angles, args.frequencies, quadrature))
        except (OSError, ValueError) as exc:
            parser.exit(1, f'{folder.name}: {exc}\n')
    a, b = runs
    try:
        result = compare(a, b)
    except ValueError as exc:
        parser.exit(1, f'{exc}\n')
    result['backend_selection']=not a['gpu'] and b['gpu']
    result['passed'] &= result['backend_selection']
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':
    main()
