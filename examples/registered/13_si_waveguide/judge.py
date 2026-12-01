#!/usr/bin/env python3
# S1 tolerance fixed 2026-11-19 12:51Z (UTC) before any S1 run
"""judge.py -- the checks of example 13 (silicon strip waveguide), on output files of `femtowave --scene waveguide`.

    judge.py check   FP32_FILE FP64_FILE --gate tools/wg_gate.py
    judge.py reverse FILE --gate tools/wg_gate.py --expect-fail W1
    judge.py s1      FP64_FILE --gate tools/wg_gate.py

check: W1-W5 of tools/wg_gate.py on both files (gpu32 profile for the fp32 file, cpu64 for the fp64 file), then
require equal recorded wavelength, grid, steps, Courant number, source location, and design-frequency monitor locations.
For comparable setups:
  E1 (reported): n_eff measured from the FDTD fields, beta_meas / k0, where beta_meas is W3's phase slope between the
     first and the last downstream plane and k0 = 2 pi / lambda0_cells, against the mode solver's n_eff in the header;
  E2 (gate): |T32 - T64| <= 1e-4 with T = |a+(last plane)|^2 / |A_inc|^2 at the design frequency.
s1: compare the existing phase extraction against an analytic symmetric-slab TE0 reference, with fixed relative
    tolerance 0.01; the same measurement must fail against 1.05 times the reference, otherwise S1 is VOID.
Exit 0 every check passes, 1 a check fails, 2 a file cannot be judged (a missing value is never a pass).
Example 13; the judge reads the scene's real record
format through tools/wg_gate.py's own reader.
"""
import cmath, math, os, subprocess, sys

E2_TOL = 1e-4
S1_TOL = 0.01
S1_ROOT_TOL = 1e-14
S1_DX_UM = 0.02
S1_LAMBDA_UM = 1.55
S1_HEIGHT_UM = 0.22
S1_N_CORE = 3.48
S1_N_CLAD = 1.444


def gate_module(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    import wg_gate
    return wg_gate


def recorded_setup(head, planes):
    setup = {}
    fields = (
        ('lambda0_cells', float),
        ('grid', lambda value: tuple(int(cell) for cell in value.split('x'))),
        ('steps', int),
        ('S', float),
        ('ks', int),
    )
    for field, parse in fields:
        try:
            setup[field] = parse(head[field])
        except KeyError:
            raise ValueError(f'header lacks {field}') from None
        except ValueError:
            raise ValueError(f'invalid {field}: {head[field]}') from None
    for field in ('lambda0_cells', 'S'):
        if not math.isfinite(setup[field]) or setup[field] <= 0:
            raise ValueError(f'invalid {field}: {head[field]}')
    if len(setup['grid']) != 3 or any(n <= 0 for n in setup['grid']):
        raise ValueError(f"invalid grid: {head['grid']}")
    if setup['steps'] <= 0 or setup['ks'] < 0:
        field = 'steps' if setup['steps'] <= 0 else 'ks'
        raise ValueError(f'invalid {field}: {head[field]}')
    setup['design-frequency monitor locations'] = sorted(k for k, rows in planes.items() if 0.0 in rows)
    return setup


def measure(head, inc, planes):
    beta, ks, lam = float(head['beta']), int(head['ks']), float(head['lambda0_cells'])
    dn = sorted(k for k in planes if k > ks)
    if len(dn) < 2 or 0.0 not in inc:
        raise ValueError('need two planes downstream and the design frequency')
    k1, k2 = dn[0], dn[-1]
    ap1, ap2 = planes[k1][0.0]['ap'], planes[k2][0.0]['ap']
    dphi = cmath.phase(ap1 / ap2); pred = beta * (k2 - k1)
    dphi += 2 * math.pi * round((pred - dphi) / (2 * math.pi))
    k0 = 2 * math.pi / lam
    T = abs(ap2) ** 2 / abs(inc[0.0]) ** 2
    vals = dict(neff_mode=float(head['n_eff']), neff_fdtd=dphi / (k2 - k1) / k0, T=T)
    if not all(math.isfinite(v) for v in vals.values()):
        raise ValueError('non-finite value')
    return vals


def run_gate(gate, fn, extra):
    r = subprocess.run([sys.executable, gate, fn] + extra, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    return r.returncode


def slab_reference():
    # All lengths here are in micrometres. V and u are dimensionless.
    k0_um = 2 * math.pi / S1_LAMBDA_UM
    V = (k0_um * S1_HEIGHT_UM / 2 *
         math.sqrt(S1_N_CORE ** 2 - S1_N_CLAD ** 2))
    lo, hi = 0.0, math.pi / 2
    # f(u) = u - V*cos(u) is strictly increasing on this interval.
    # Endpoints bracket its unique fundamental TE root.
    while hi - lo > S1_ROOT_TOL:
        mid = (lo + hi) / 2
        if mid - V * math.cos(mid) > 0:
            hi = mid
        else:
            lo = mid
    u = (lo + hi) / 2
    neff = math.sqrt(
        S1_N_CORE ** 2 - (2 * u / (S1_HEIGHT_UM * k0_um)) ** 2
    )
    beta_ref = neff * k0_um * S1_DX_UM  # rad/cell
    if not all(math.isfinite(v) and v > 0 for v in (neff, beta_ref)):
        raise ValueError('invalid analytic slab reference')
    return neff, beta_ref


def judge_s1(gate, fn):
    try:
        wg = gate_module(gate)
        head, inc, planes = wg.load(fn)
        lam = float(head['lambda0_cells'])
        beta_header = float(head['beta'])
        if not math.isfinite(lam) or lam <= 0:
            raise ValueError('missing or invalid lambda0_cells')
        if not math.isfinite(beta_header):
            raise ValueError('non-finite header beta')
        if not math.isclose(
                lam, S1_LAMBDA_UM / S1_DX_UM,
                rel_tol=1e-12, abs_tol=0.0):
            raise ValueError('lambda0_cells disagrees with registered S1 setup')
        ks = int(head['ks'])
        dn = sorted(k for k in planes if k > ks)
        if ks != 50 or dn != [80, 180]:
            raise ValueError('need registered source 50 and downstream planes 80,180')

        # These are the exact fields consumed by measure(), not a new
        # projection or amplitude estimator. Validate before phase extraction.
        for label, value in (
                ('ap(80)', planes[80][0.0]['ap']),
                ('ap(180)', planes[180][0.0]['ap']),
                ('A_inc', inc[0.0])):
            z = complex(value)
            if not (math.isfinite(z.real) and math.isfinite(z.imag)):
                raise ValueError('non-finite ' + label)
            if z == 0:
                raise ValueError('zero ' + label)

        # Preserve the existing phase convention and header-beta unwrapping.
        # Existing k0 = 2*pi/lambda0_cells is rad/cell, so this recovers
        # dphi/(k2-k1) in rad/cell, matching beta_ref below.
        measured = measure(head, inc, planes)
        beta_meas = measured['neff_fdtd'] * (2 * math.pi / lam)
        neff_ref, beta_ref = slab_reference()

        relative = abs(beta_meas - beta_ref) / beta_ref
        bad_ref = 1.05 * beta_ref
        negative_relative = abs(beta_meas - bad_ref) / bad_ref
        if not all(math.isfinite(v) for v in
                   (beta_meas, relative, negative_relative)):
            raise ValueError('non-finite S1 result')
    except Exception as e:
        print('VOID S1:', e)
        return 2

    print('  S1 n_eff analytic %.12f; beta_ref %.12f rad/cell; '
          'beta_meas %.12f rad/cell' % (neff_ref, beta_ref, beta_meas))
    print('  S1 negative control relative error %.8e (tol %g): %s' %
          (negative_relative, S1_TOL,
           'FAIL (required)' if negative_relative > S1_TOL
           else 'PASS (invalidates S1)'))

    if negative_relative <= S1_TOL:
        print('VOID S1: corrupted reference did not fail')
        return 2

    ok = relative <= S1_TOL
    print('  %s S1 relative beta error %.8e (tol %g)' %
          ('PASS' if ok else 'FAIL', relative, S1_TOL))
    return 0 if ok else 1


def main(a):
    if a and a[0] == 's1':
        if len(a) != 4 or a[2] != '--gate':
            print(__doc__); return 2
        return judge_s1(a[3], a[1])
    if len(a) < 2 or a[0] not in ('check', 'reverse') or '--gate' not in a:
        print(__doc__); return 2
    gate = a[a.index('--gate') + 1]
    if a[0] == 'reverse':
        exp = a[a.index('--expect-fail') + 1]
        rc = run_gate(gate, a[1], ['--expect-fail', exp])
        print('reverse test (%s must fail): %s' % (exp, {0: 'bitten', 1: 'NOT bitten'}.get(rc, 'VOID')))
        return rc
    f32, f64 = a[1], a[2]
    rc = 0
    for fn, prof in ((f32, 'gpu32'), (f64, 'cpu64')):
        print('== %s (%s)' % (os.path.basename(fn), prof))
        g = run_gate(gate, fn, ['--profile', prof])
        rc = max(rc, g)
    try:
        wg = gate_module(gate)
        data32, data64 = wg.load(f32), wg.load(f64)
        setup32 = recorded_setup(data32[0], data32[2])
        setup64 = recorded_setup(data64[0], data64[2])
        for field, value32 in setup32.items():
            value64 = setup64[field]
            if value32 != value64:
                raise ValueError(f'{field} mismatch: FP32 {value32}, FP64 {value64}')
        m32, m64 = measure(*data32), measure(*data64)
    except Exception as e:
        print('CANNOT JUDGE:', e); return 2
    for name, m in (('fp32', m32), ('fp64', m64)):
        print('  E1 %s n_eff FDTD %.8f, mode solver %.8f, relative %.2e (reported)' %
              (name, m['neff_fdtd'], m['neff_mode'], abs(m['neff_fdtd'] / m['neff_mode'] - 1)))
    d = abs(m32['T'] - m64['T'])
    ok = d <= E2_TOL
    print('  %s E2 |T32 - T64| = %.3e (tol %g); T32 %.8f T64 %.8f' % ('ok  ' if ok else 'FAIL', d, E2_TOL, m32['T'], m64['T']))
    if not ok:
        rc = max(rc, 1)
    return rc


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
