#!/usr/bin/env python3
"""Execute preregistered interface cases serially; retain every observation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from manual_contract import audit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('legacy', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--run', required=True)
    parser.add_argument('--shard', choices=('single', 'multi'), default='single')
    parser.add_argument('--case', action='append', default=[], help='run only this case ID (repeatable)')
    parser.add_argument('--bin-dir', type=Path, default=Path('bin'))
    args = parser.parse_args()
    root = Path.cwd().resolve()
    plan = json.loads(args.plan.read_text())
    legacy = json.loads(args.legacy.read_text())
    cases = [case for case in plan['cases']
             if (case.get('hardware') == 'two-gpus') == (args.shard == 'multi')]
    if args.case:
        missing = set(args.case) - {case['id'] for case in cases}
        if missing:
            parser.error('case IDs outside the selected shard: ' + ', '.join(sorted(missing)))
        cases = [case for case in cases if case['id'] in args.case]
    if not cases:
        parser.error('the selected shard contains no cases')
    args.out.mkdir(parents=True, exist_ok=False)
    observations = []
    pairs = {}
    clean = {k: v for k, v in os.environ.items() if not k.startswith('FDTD_')}
    (root/'hunt_structure.json').write_text(json.dumps({
        'femtowave_structure': 1, 'units': 'nm',
        'materials': {'glass': {'eps': 2.25}},
        'objects': [{'name': 'particle', 'shape': 'sphere', 'material': 'glass',
                     'center': [0, 0, 2], 'radius': 2}]}))
    (root/'hunt_empty_particles.txt').write_text('')
    for case in cases:
        run = args.out/case['id']
        run.mkdir()
        binary = root/args.bin_dir/case['binary']
        command = [str(binary), '--scene', case['scene']] + [a.replace('@ROOT@', str(root)) for a in case['args']]
        env = clean | {k: v.replace('@ROOT@', str(root)) for k, v in case['env'].items()}
        obs = dict(id=case['id'], run=args.run, evidence_kind='solver-runtime',
                   command=shlex.join(['env']+[k+'='+v for k,v in case['env'].items()]+
                                      [str(args.bin_dir/case['binary']), '--scene',case['scene']]+case['args']))
        start = time.monotonic()
        try:
            obs['binary_sha256'] = digest(binary)
            proc = subprocess.run(command, env=env, cwd=run, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=case.get('timeout_seconds', 300))
            obs.update(rc=proc.returncode, stdout=proc.stdout)
            # Include real output metadata, so an absent stdout banner cannot
            # conceal the state recorded by the solver on successful finish.
            for p in sorted(run.rglob('*')):
                if p.name in ('build_info.txt', 'solver_summary.txt'):
                    obs['stdout'] += '\n'+p.read_text(errors='replace')
            actual = dict(re.findall(r'^\[contract\] ([^=]+)=(.*)$', obs['stdout'], re.M))
            for key, expected in case.get('state', {}).items():
                got = actual.get(key)
                try:
                    good = got is not None and math.isclose(float(got), float(expected), rel_tol=1e-14, abs_tol=0)
                except ValueError:
                    good = got == expected
                if not good:
                    obs['contract_error'] = f'live state {key}: expected {expected}, observed {got}'
            # Exact file equality is an interface/default-equivalence check,
            # never a spectral-accuracy tolerance. Require a nonempty artifact.
            artifacts = {str(p.relative_to(run)): digest(p) for p in sorted(run.rglob('*'))
                         if p.is_file() and 'spectra' in p.name and p.suffix == '.dat' and p.stat().st_size}
            obs['artifacts_sha256'] = artifacts
            obs['file_facts'] = {}
            for name in case.get('required_files', {}):
                path = run/name
                if path.is_file():
                    data = path.read_bytes()
                    obs['file_facts'][name] = dict(bytes=len(data), sha256=digest(path),
                                                 header=data.decode(errors='replace').splitlines()[0] if data else '')
                    artifacts[name] = digest(path)
            if case.get('pair'):
                pair = case['pair']
                if not artifacts:
                    obs['contract_error'] = 'default pair has no spectrum artifact'
                if pair in pairs and artifacts != pairs[pair]:
                    obs['contract_error'] = 'omitted and explicit default artifacts differ'
                pairs[pair] = artifacts
        except subprocess.TimeoutExpired as error:
            value = error.stdout or ''
            if isinstance(value, bytes):
                value = value.decode(errors='replace')
            obs.update(rc=None, stdout=value, timeout=True)
        except OSError as error:
            obs.update(rc=None, stdout=type(error).__name__, infrastructure_error=True)
        obs['seconds'] = round(time.monotonic()-start, 3)
        obs['stdout'] = obs['stdout'].replace(str(root), '@ROOT@').replace(str(run), '@RUN@')
        (run/'console.txt').write_text(obs['stdout'])
        observations.append(obs)
        result = audit(plan, observations, legacy)
        row = next(r for r in result['addendum_results'] if r['id'] == case['id'])
        print(f"[{row['verdict']}] {case['id']} rc={obs['rc']} {obs['seconds']}s {row['reason']}", flush=True)
        patterns = [r'^\s*FATAL[^\n]*' if case['kind'] == 'refusal' else case['pattern']]
        if case.get('active_default_check'):
            patterns.append(r'^\[AUTOSTOP_CHECK\].*')
        for pattern in patterns:
            match = re.search(pattern, obs['stdout'], re.MULTILINE)
            if match is not None:
                end = obs['stdout'].find('\n', match.end())
                start = obs['stdout'].rfind('\n', 0, match.start()) + 1
                line = obs['stdout'][start:end if end >= 0 else None].strip()
                print(f"[OBSERVED] {case['id']} {line}", flush=True)
        for name, fact in obs.get('file_facts', {}).items():
            print(f"[OBSERVED] {case['id']} {name} {fact['header']}", flush=True)
        (args.out/'observations.json').write_text(json.dumps(observations, indent=2)+'\n')
        (args.out/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    for family, verdict in result['families'].items():
        print(f'[{verdict}] {family}', flush=True)
    # An individual shard cannot establish the unexecuted hardware family.
    selected = [r for r in result['addendum_results'] if r['id'] in {o['id'] for o in observations}]
    return 1 if any(r['verdict']=='FAIL' for r in selected) else 2 if any(r['verdict']=='VOID' for r in selected) else 0


if __name__ == '__main__':
    raise SystemExit(main())
