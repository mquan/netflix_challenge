#!/usr/bin/env python3
"""Extend the fixed Phase 0 core rehearsal with matched B3/B4 posterior windows.

Each P2 checkpoint is continued twice from the same RNG state: once with P2 as
the probe, once with the original probe as the probe. Both predictions average
the same new sweeps. The checkpoints used by Round 10 are never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/Users/quan/workspace/netflix_challenge')
P2 = SOURCE / 'artifacts/validation/train-matched-20260927.bin'
VIEW = SOURCE / 'artifacts/rehearsal/matched-train-original-probe.bin'
DATA = SOURCE / 'data/processed/netflix.bin'
CORE = SOURCE / 'artifacts/rehearsal/spec-core.json'
OUT = ROOT / 'artifacts/rehearsal-bayes'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def absolute_core():
    spec = json.loads(CORE.read_text())
    for part in spec.values():
        part['data'] = str(SOURCE / part['data'])
        for key in ('columns', 'support'):
            part[key] = [str(SOURCE / name) for name in part.get(key, [])]
    return spec


def paths(name):
    return {
        'checkpoint': SOURCE / f'artifacts/bayes/{name}-p2-r128.bin',
        'b': SOURCE / f'artifacts/r8/{name}-full-r128.s0160.f32',
        'fit': OUT / f'{name}.p2.f32',
        'a': OUT / f'{name}.probe.f32',
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true', help='verify inputs and print commands')
    ap.add_argument('--blend-only', action='store_true',
                    help='finish blending existing verified B3/B4 continuations')
    ap.add_argument('--wait-for-round10', action='store_true',
                    help='start sampling only after the B5 chain completes')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--sweeps', type=int, default=32, help='new sweeps after checkpoint 160')
    args = ap.parse_args()
    if args.sweeps < 1 or args.threads < 1:
        ap.error('sweeps and threads must be positive')
    binary = ROOT / 'build/netflix'
    spec = absolute_core()
    inputs = [binary, P2, VIEW, DATA, CORE]
    commands = []
    for name in ('B3', 'B4'):
        p = paths(name)
        inputs += [p['checkpoint'], p['b']]
        for label, data in (('fit', P2), ('a', VIEW)):
            target = p[label]
            command = [str(binary), 'bayes', '--data', str(data),
                       '--init-model', str(p['checkpoint']),
                       '--model', str(OUT / f'{name}.{label}.bin'),
                       '--predictions', str(target), '--reset-probe-mean',
                       '--samples', str(160 + args.sweeps), '--threads', str(args.threads)]
            if label == 'a':
                command += ['--fingerprint-data', str(P2)]
            commands.append((name, label, command))
            spec[label]['columns'].append(str(target))
        spec['b']['columns'].append(str(p['b']))
    inputs += [Path(path) for part in absolute_core().values()
               for path in [part['data']] + part['columns'] + part['support']]
    missing = [str(path) for path in inputs if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    for name, label, command in commands:
        print(name, label, ' '.join(command), flush=True)
    if args.check:
        return
    if args.blend_only:
        progress = json.loads((OUT / 'progress.json').read_text())
        if set(progress.get('outputs', {})) != {'B3.fit', 'B3.a', 'B4.fit', 'B4.a'}:
            raise ValueError('all four continuation outputs are required')
        for name in ('B3', 'B4'):
            for label in ('fit', 'a'):
                key = f'{name}.{label}'
                if digest(paths(name)[label]) != progress['outputs'][key]:
                    raise ValueError(f'continuation output changed: {key}')
        run_blend(progress)
        return
    if args.wait_for_round10:
        status = SOURCE / 'experiments/B5-chain.status.json'
        while True:
            state = json.loads(status.read_text()).get('state')
            if state == 'complete':
                break
            if state in ('failed', 'stopped'):
                raise RuntimeError(f'Round 10 ended with state {state}; inspect it before starting rehearsal')
            print(f'Waiting for Round 10 (state={state})', flush=True)
            time.sleep(60)
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'{OUT} must be empty for a new run')
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'inputs': {str(path): digest(path) for path in dict.fromkeys(inputs)},
              'sweeps': args.sweeps, 'threads': args.threads, 'commands': commands}
    (OUT / 'plan.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, label, command in commands:
        with (OUT / f'{name}.{label}.log').open('x') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        report.setdefault('outputs', {})[f'{name}.{label}'] = digest(paths(name)[label])
        (OUT / 'progress.json').write_text(json.dumps(report, indent=2) + '\n')
    (OUT / 'spec.json').write_text(json.dumps(spec, indent=2) + '\n')
    run_blend(report)


def run_blend(report):
    blend = [sys.executable, str(SOURCE / 'scripts/rehearsal_blend.py'),
             '--spec', str(OUT / 'spec.json'), '--output', str(OUT / 'P0-core-B34'),
             '--threads', '1', '--processes', '3']
    with (OUT / 'blend.log').open('w') as log:
        subprocess.run(blend, check=True, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT)
    report['blend'] = str(OUT / 'P0-core-B34.json')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
