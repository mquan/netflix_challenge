"""Evaluate the second warm-start pass against J2 on the same-day ensemble."""
from pathlib import Path
import subprocess
import time

import numpy as np

import own_rank128_warm_neighbors as training
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

PARENT = Path('experiments/OWN-implicit-same-day-20261127.json')
ROOT = Path('artifacts/own-rank128-early-neighbors-20261127')
RESULT = Path('experiments/OWN-rank128-early-neighbors-20261127.json')


def main():
    ROOT.mkdir(exist_ok=True)
    p = stable.read(PARENT)
    rule = stable.read(training.PROTOCOL)
    assert ne.sha(rule['command'][0]) == rule['binary_sha256']
    save(ROOT/'protocol.json',dict(epoch=2,parent_sha256=p['selected_sha256'],training_protocol_sha256=ne.sha(training.PROTOCOL),
                                   rule='Screen pass 2 minus J2 with activity weights. Require lower pooled RMSE and four improved held-user folds.'))
    log = training.ROOT/'train.log'
    while True:
        lines = log.read_text().splitlines()
        if any(line.startswith('epoch=2 ') for line in lines):
            break
        errors = [line for line in lines if line.startswith('error:')]
        if errors:
            save(RESULT,dict(model=__doc__,state='unavailable',reason=errors[-1],parent_sha256=p['selected_sha256'],
                             training_protocol_sha256=ne.sha(training.PROTOCOL),training_log_sha256=ne.sha(log)))
            return
        time.sleep(5)
    model = training.ROOT/'integrated.bin'
    raw_file = ROOT/'combined.f32'
    cmd = [rule['command'][0],'eval-integrated','--data','data/processed/netflix.bin','--graph','artifacts/neighbors64.bin',
           '--model',str(model),'--append-unlabeled-queries',str(ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin'),
           '--predictions',str(raw_file)]
    for attempt in range(2):
        run = subprocess.run(cmd,capture_output=True,text=True,check=True)
        if 'epoch=2' in run.stdout.split():
            break
        assert 'epoch=1' in run.stdout.split() and attempt==0
        time.sleep(5)
    assert 'epoch=2' in run.stdout.split()
    combined = np.memmap(raw_file,'<f4','r')
    probe = training.ROOT/'integrated.f32'
    n = 1408395
    np.testing.assert_array_equal(combined[:n],np.fromfile(probe,'<f4'))
    assert not any(line.startswith('epoch=3 ') for line in log.read_text().splitlines())
    manifest = stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')['models']
    ref = joint.read_float(manifest['J2-joint128-reg02']['vector'],rule['reference_sha256'])
    assert len(combined)==len(ref)==4225526
    assert ne.sha(p['known_vector']) == p['known_sha256']
    rows = ret.map_rows()
    held,ctrl,score,w,ok = screen(p,np.load(p['known_vector']),combined[rows].astype(float)-ref[rows])
    rec = dict(model=__doc__,epoch=2,parent_sha256=p['selected_sha256'],training_protocol_sha256=ne.sha(training.PROTOCOL),
               source_sha256=ne.sha(raw_file),reference_sha256=rule['reference_sha256'],verified_probe_rows=n,
               control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        q = joint.read_float(p['qualifying_vector'],p['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,q,combined[n:].astype(float)-ref[n:],w)
    save(RESULT,rec)
    print(ok,score,rec.get('qualifying'))


if __name__ == '__main__':
    main()
