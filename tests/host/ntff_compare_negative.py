"""Exercise the NTFF comparator CLI with complete and corrupted run pairs."""
import json
from math import hypot, isclose
from pathlib import Path
import subprocess
import sys
import tempfile

TOOL = Path(__file__).resolve().parents[2] / 'tools/ntff_compare.py'
LOG = (
    'FF E 0 1.41421356 1 0 0 1\n'
    'FF E 90 0.0001 0.0001 0 0 0\n'
    'FF H 0 1 1 0 0 0\n'
    'FF H 90 0 0 0 0 0\n'
    'QUAD_QSCA 8 16 1\n'
)
SPECTRUM = '300 1 1 0\n900 1 1 0\n'


def write_case(folder, gpu=False):
    folder.mkdir()
    (folder / 'rc.txt').write_text('0\n')
    (folder / 'wall_s.txt').write_text('1.0\n')
    (folder / 'fdtd_spectra_test.dat').write_text(SPECTRUM)
    (folder / 'run.txt').write_text(LOG + ('[NTFF-GPU] ZGEMM: fixture\n' if gpu else ''))


def check(cpu, gpu, name, *, diagnostic=None, metric=None, quadrature=None):
    command = [sys.executable, str(TOOL), str(cpu), str(gpu), '--angles', '2', '--frequencies', '2']
    if quadrature is not None:
        command.extend(['--quadrature', *quadrature])
    result = subprocess.run(command, capture_output=True, text=True)
    expected = 0 if diagnostic is None and metric is None else 1
    if result.returncode != expected:
        raise AssertionError(f'{name}: wrong exit status\n{result.stdout}\n{result.stderr}')
    if diagnostic is not None:
        if diagnostic not in result.stderr or 'Traceback' in result.stderr:
            raise AssertionError(f'{name}: missing diagnostic {diagnostic!r}\n{result.stderr}')
        detail = diagnostic
    else:
        verdict = json.loads(result.stdout)
        if verdict['passed'] != (expected == 0):
            raise AssertionError(f'{name}: wrong JSON verdict {verdict}')
        if metric is not None:
            key, expected_metric = metric
            actual = verdict[key]
            matches = (isclose(actual, expected_metric, rel_tol=1e-12)
                       if isinstance(expected_metric, float) else actual == expected_metric)
            if not matches:
                raise AssertionError(f'{name}: wrong metric {verdict}')
            detail = f'{key}={verdict[key]!r}'
        else:
            detail = 'passed=True'
    print(f'NTFF comparator {name}: {detail}')


def main():
    with tempfile.TemporaryDirectory(prefix='ntff-negative-') as tmp:
        root = Path(tmp)
        cpu, gpu = root / 'cpu', root / 'gpu'
        write_case(cpu)
        write_case(gpu, True)
        cpu_log, gpu_log = cpu / 'run.txt', gpu / 'run.txt'
        clean_gpu = gpu_log.read_text()
        check(cpu, gpu, 'identical')
        check(cpu, gpu, 'prescribed', quadrature=('8', '16'))

        for name, old, new, diagnostic in (
            ('missing plane in both runs', 'FF H ', 'FF E ', 'missing H cut'),
            ('wrong plane', 'FF E 0 ', 'FF X 0 ', 'unexpected cut plane'),
            ('short cut', 'FF H 90 0 0 0 0 0\n', '', 'H cut row count: expected 2, got 1'),
            ('duplicate angle', 'FF H 90 ', 'FF H 0 ', 'duplicate angle in H cut'),
            ('incorrect magnitude', '1.41421356', '99', 'cut magnitude mismatch in E cut at angle 0'),
            ('zero-field magnitude', 'FF H 90 0 ', 'FF H 90 1e-30 ', 'cut magnitude mismatch in H cut'),
            ('mismatched quadrature', 'QUAD_QSCA 8 16', 'QUAD_QSCA 6 9',
             'quadrature dimensions differ between runs'),
            ('zero dimension', 'QUAD_QSCA 8 16', 'QUAD_QSCA 0 16', 'positive integers'),
            ('negative dimension', 'QUAD_QSCA 8 16', 'QUAD_QSCA 8 -16', 'positive integers'),
            ('nonintegral dimension', 'QUAD_QSCA 8 16', 'QUAD_QSCA 8.5 16', 'positive integers'),
            ('missing dimension', 'QUAD_QSCA 8 16', 'QUAD_QSCA 8', 'expected one QUAD_QSCA record'),
            ('direction', 'FF E 0 ', 'FF E 1 ', 'directions'),
        ):
            gpu_log.write_text(clean_gpu.replace(old, new))
            cpu_log.write_text(LOG.replace(old, new) if name == 'missing plane in both runs' else LOG)
            check(cpu, gpu, name, diagnostic=diagnostic)

        # Exercise both input roles and a prescription that disagrees with equal logs.
        gpu_log.write_text(clean_gpu)
        cpu_log.write_text(LOG.replace('1.41421356', '99'))
        check(cpu, gpu, 'incorrect reference magnitude', diagnostic='cpu: cut magnitude mismatch')
        cpu_log.write_text(LOG)
        check(cpu, gpu, 'wrong prescribed dimensions', diagnostic='dimensions differ from prescribed',
              quadrature=('6', '9'))

        for name, old, new, metric in (
            ('amplitude', 'FF H 0 1 1', 'FF H 0 2 2', ('complex_error', 1 / hypot(1, 1))),
            ('phase', '0.0001 0 0 0', '0 0.0001 0 0', ('phase_rad', 1.5707963267948966)),
            ('qsca', 'QUAD_QSCA 8 16 1', 'QUAD_QSCA 8 16 2', ('qsca_error', 1.0)),
            ('wrong backend', '[NTFF-GPU] ZGEMM: fixture\n', '', ('backend_selection', False)),
        ):
            gpu_log.write_text(clean_gpu.replace(old, new))
            check(cpu, gpu, name, metric=metric)

        gpu_log.write_text(clean_gpu)
        gpu_spectrum = gpu / 'fdtd_spectra_test.dat'
        gpu_spectrum.write_text(SPECTRUM.replace('900 1', '900  1'))
        check(cpu, gpu, 'spectrum bytes', metric=('exact_spectrum', False))
        for folder in (cpu, gpu):
            (folder / 'fdtd_spectra_test.dat').write_text(SPECTRUM.replace('300 1', '300 nan'))
        check(cpu, gpu, 'both nonfinite spectra', diagnostic='spectrum shape/finiteness')
        for folder in (cpu, gpu):
            (folder / 'fdtd_spectra_test.dat').write_text(SPECTRUM)

        (gpu / 'rc.txt').write_text('1\n')
        check(cpu, gpu, 'failed run', diagnostic='nonzero rc')
        (gpu / 'rc.txt').write_text('0\n')
        gpu_log.write_text('')
        check(cpu, gpu, 'empty log', diagnostic='missing E cut')
        gpu_log.unlink()
        check(cpu, gpu, 'missing log', diagnostic='run.txt')

    print('[OK] NTFF_COMPARATOR_HOST')


if __name__ == '__main__':
    main()
