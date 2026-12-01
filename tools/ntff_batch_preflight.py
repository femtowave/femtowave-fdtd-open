"""Host screen of NTFF mirror expansion and panelled complex projection."""
import numpy as np


def check():
    rng=np.random.default_rng(7283)
    positions=rng.normal(size=(137,3))
    currents=rng.normal(size=(137,6))+1j*rng.normal(size=(137,6))
    directions=rng.normal(size=(259,3))
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    worst=0.0
    for sym_x,sym_y in ((0,0),(1,0),(0,1),(1,1)):
        for k in (2.7,-2.7):
            reference=np.zeros((259,6),dtype=complex)
            xp=[];jp=[]
            for sx in range(sym_x+1):
                for sy in range(sym_y+1):
                    reflection=np.array([-1 if sx else 1,1,-1 if sy else 1])
                    nsign=(-1 if sx else 1)*reflection
                    msign=(-1 if sy else 1)*reflection
                    signs=np.concatenate((nsign,msign))
                    # Existing CPU algorithm: reflect each observation direction,
                    # integrate simulated surface, then reflect/sign its potentials.
                    half=np.exp(1j*k*(directions*reflection)@positions.T)@currents
                    reference+=half*signs
                    xp.append(positions*reflection);jp.append(currents*signs)
            xp=np.concatenate(xp);jp=np.concatenate(jp)
            result=np.zeros_like(reference)
            # Deliberately ragged panels in both dimensions exercise beta=0/1
            # and final leading dimensions independently of the CUDA constants.
            for db in range(0,259,128):
                for sb in range(0,len(xp),61):
                    phase=np.exp(1j*k*directions[db:db+128]@xp[sb:sb+61].T)
                    result[db:db+128]+=phase@jp[sb:sb+61]
            error=np.max(np.abs(result-reference))/max(1.,np.max(np.abs(reference)))
            if not np.isfinite(result).all() or error>1e-12:
                raise AssertionError((sym_x,sym_y,k,error))
            worst=max(worst,float(error))
    # An incorrect PEC image sign must not accidentally satisfy the gate.
    mirrored=np.exp(1j*2.7*(directions*np.array([-1,1,1]))@positions.T)@currents
    if np.max(np.abs(2*mirrored[:,:3]))<1e-3:
        raise AssertionError('negative image-sign control is ineffective')
    print(f'NTFF host projection/symmetry/partial-panel screen PASS max_normalized_error={worst:.9g}')


if __name__=='__main__':
    check()
