#!/usr/bin/env python3
"""Match full-train B3/B4 posterior windows to the completed P2 continuations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from rehearsal_bayes import ROOT, SOURCE, DATA, OUT, digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--wait-for-knnf', action='store_true')
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    progress = json.loads((OUT / 'complete.json').read_text())
    if progress['sweeps'] != 32 or set(progress['outputs']) != {'B3.fit', 'B3.a', 'B4.fit', 'B4.a'}:
        raise ValueError('expected the completed 32-sweep paired rehearsal')
    spec = json.loads((OUT / 'spec.json').read_text())
    commands = []
    for name in ('B3', 'B4'):
        checkpoint = SOURCE / f'artifacts/bayes/{name}-full-r128.bin'
        target = OUT / f'{name}.b-matched.f32'
        model = OUT / f'{name}.b-matched.bin'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        command = [str(ROOT / 'build/netflix'), 'bayes', '--data', str(DATA),
                   '--init-model', str(checkpoint), '--model', str(model),
                   '--predictions', str(target), '--reset-probe-mean',
                   '--samples', '192', '--threads', str(args.threads)]
        commands.append((name, command))
        spec['b']['columns'][-2 if name == 'B3' else -1] = str(target)
    for name, command in commands:
        print(name, ' '.join(command), flush=True)
    if args.check:
        return
    if args.wait_for_knnf:
        status = SOURCE / 'experiments/R10-KNNF-chain.status.json'
        while True:
            state = json.loads(status.read_text()).get('state')
            if state == 'complete':
                break
            if state in ('failed', 'stopped'):
                raise RuntimeError(f'Round 10 KNNF ended with state {state}')
            print(f'Waiting for KNNF (state={state})', flush=True)
            time.sleep(60)
    report = {'source': str(OUT / 'complete.json'), 'checkpoint_hashes': {
        name: digest(SOURCE / f'artifacts/bayes/{name}-full-r128.bin') for name in ('B3', 'B4')},
        'commands': commands}
    for name, command in commands:
        target = OUT / f'{name}.b-matched.f32'
        if target.exists():
            raise FileExistsError(target)
        with (OUT / f'{name}.b-matched.log').open('x') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        report.setdefault('outputs', {})[name] = digest(target)
        (OUT / 'match-progress.json').write_text(json.dumps(report, indent=2) + '\n')
    matched_spec = OUT / 'spec-matched.json'
    matched_spec.write_text(json.dumps(spec, indent=2) + '\n')
    output = OUT / 'P0-core-B34-matched'
    blend = [sys.executable, str(SOURCE / 'scripts/rehearsal_blend.py'),
             '--spec', str(matched_spec), '--output', str(output),
             '--threads', '1', '--processes', '3']
    with (OUT / 'blend-matched.log').open('x') as log:
        subprocess.run(blend, check=True, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT)
    report['blend'] = str(output) + '.json'
    (OUT / 'match-complete.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
