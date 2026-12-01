#!/usr/bin/env python3
"""Stand-in for a femtowave binary in .github/ci/verifier_negative.sh (no GPU needed).

The verifiers are run unchanged through their real entry points; only the compiler (a fake nvcc that writes a
one-line wrapper around this file) and the binaries are replaced. This file writes PREPARED outputs, so the
comparison and judging stages of the verifiers see exactly the files a test case wants them to see.

  fakebin.py <binary name> <args of the binary...>

The binary name selects a tag: vrf_* -> vrf, flip_* -> flip, acc64_* -> acc64, pbc_* -> pbc, ...;
femtowave / femtowave_fp64 keep their full name. The lookup key is
  open-space arguments (nmax scene gridN nfreq radius):   <tag>_<nmax>_<scene>_<gridN>[_<FDTD_DFT_BACKEND>]
  option arguments (--dx-nm D ...):                      <tag>_dx<D>
and in $FAKE_DIR:
  <key>.dat   -> written as fdtd_spectra_fake.dat (absent: no spectra file is written)
  <key>.mon   -> written as fdtd_monitors_fake.dat
  <key>.out   -> printed to stdout
  <key>.rc    -> exit code (default 0)
  $FAKE_SLEEP_MS -> sleep this long before exiting (the run-length checks of verify_pbc.sh)
Built-in stdout: acc* prints the backend lines verify_accuracy.sh looks for; option-style runs print
"Step N / N" and two "Saved" lines (the fairness check of verify_pbc.sh).
"""
import os, shutil, sys, time

name, args = sys.argv[1], sys.argv[2:]
D = os.environ['FAKE_DIR']
tag = name if name.startswith('femtowave') else name.split('_')[0]
if args and not args[0].startswith('-'):
    key = '%s_%s_%s_%s' % (tag, args[0], args[1], args[2])
    be = os.environ.get('FDTD_DFT_BACKEND')
    if be:
        key += '_' + be
        if tag.startswith('acc'):
            print('Monitor backend: RunningDFT' if be == 'running' else
                  'C32: T=256  inner=%s' % ('fp64 DGEMM' if tag == 'acc64' else 'fp32 SGEMM'))
else:
    opt = dict(zip(args[::1], args[1::1]))
    key = '%s_dx%s' % (tag, opt.get('--dx-nm', ''))
    if '--nmax' in opt:
        print('Step %s / %s' % (opt['--nmax'], opt['--nmax']))
    print('Saved spectra\nSaved monitors')
p = os.path.join(D, key)
if os.path.exists(p + '.out'):
    sys.stdout.write(open(p + '.out').read())
if os.path.exists(p + '.dat'):
    shutil.copyfile(p + '.dat', 'fdtd_spectra_fake.dat')
if os.path.exists(p + '.mon'):
    shutil.copyfile(p + '.mon', 'fdtd_monitors_fake.dat')
time.sleep(int(os.environ.get('FAKE_SLEEP_MS', '0')) / 1000.0)
sys.exit(int(open(p + '.rc').read()) if os.path.exists(p + '.rc') else 0)
