"""Train a time-decayed neighborhood branch matched to the static epoch-32 continuation."""
import subprocess
from pathlib import Path

import numpy as np

import own_integrated_continuation as control
from own_epoch23_factor_regularization import RESULT as PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

ROOT = Path('artifacts/own-temporal-neighbor-continuation-20261127')
RESULT = Path('experiments/OWN-temporal-neighbor-continuation-20261127.json')
PROTOCOL = Path('experiments/OWN-temporal-neighbor-continuation-protocol-20261127.json')


def main():
    ROOT.mkdir(exist_ok=True)
    parent = stable.read(PARENT)
    rule = stable.read(control.OUT/'protocol.json')
    cmd = rule['command'].copy()
    assert ne.sha(cmd[0]) == rule['binary_sha256']
    initial = cmd[cmd.index('--init-model')+1]
    assert ne.sha(initial) == rule['init_sha256']
    assert ne.sha(initial+'.nbr') == rule['neighbors_sha256']
    assert '--fixed-epoch' in cmd and cmd[cmd.index('--iterations')+1]=='32'
    for flag, name in [('--model','epoch32.bin'),('--predictions','epoch32.f32')]:
        cmd[cmd.index(flag)+1] = str(ROOT/name)
    cmd.extend(['--temporal-neighbors','1'])
    save(PROTOCOL,dict(command=cmd,control_protocol_sha256=ne.sha(control.OUT/'protocol.json'),
                       parent_sha256=parent['selected_sha256'],rule='Test temporal minus static at epoch 32. Use rating-support weights. Require lower pooled and four improved held-user folds before qualifying export.'))
    with (ROOT/'train.log').open('x') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    for folder, temporal in [(ROOT,1),(control.OUT,0)]:
        log = (folder/'train.log').read_text().splitlines()
        assert f'temporal_neighbors={temporal} ' in log[0]
        assert any(line.startswith('epoch=32 ') for line in log)
    endpoints = [np.fromfile(folder/'epoch32.f32','<f4') for folder in (ROOT,control.OUT)]
    assert all(len(v)==1408395 and np.isfinite(v).all() for v in endpoints)
    rows = ret.map_rows()
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    held,ctrl,score,w,ok = screen(parent,np.load(parent['known_vector']),endpoints[0][rows].astype(float)-endpoints[1][rows])
    rec = dict(model=__doc__,protocol_sha256=ne.sha(PROTOCOL),parent_sha256=parent['selected_sha256'],
               endpoint_hashes=[ne.sha(folder/'epoch32.f32') for folder in (ROOT,control.OUT)],
               control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        vectors = []
        for label,folder,probe in zip(('temporal','static'),(ROOT,control.OUT),endpoints):
            combined = ROOT/(label+'-combined.f32')
            subprocess.run([cmd[0],'eval-integrated','--data',cmd[cmd.index('--data')+1],
                            '--model',str(folder/'epoch32.bin'),'--graph',cmd[cmd.index('--graph')+1],
                            '--append-unlabeled-queries',str(ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin'),
                            '--predictions',str(combined)],check=True)
            raw = np.memmap(combined,'<f4','r')
            assert len(raw)==4225526
            np.testing.assert_array_equal(raw[:len(probe)],probe)
            vectors.append(raw[len(probe):])
            rec[label+'_combined_sha256'] = ne.sha(combined)
        q = joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,q,vectors[0].astype(float)-vectors[1],w)
    save(RESULT,rec)


if __name__ == '__main__':
    main()
