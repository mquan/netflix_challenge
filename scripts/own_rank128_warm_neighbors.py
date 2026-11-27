"""Warm-start five integrated-neighborhood passes from the locally trained rank-128 J2 factors."""
from pathlib import Path
import subprocess

import numpy as np

from own_epoch32_snapshot_mix import PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

ROOT = Path('artifacts/own-rank128-warm-neighbors-20261127')
RESULT = Path('experiments/OWN-rank128-warm-neighbors-20261127.json')
PROTOCOL = Path('experiments/OWN-rank128-warm-neighbors-protocol-20261127.json')


def main():
    ROOT.mkdir(exist_ok=True)
    parent = stable.read(PARENT)
    manifest = stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')
    src = manifest['models']['J2-joint128-reg02']
    assert ne.sha(src['training_receipt']) == src['receipt_sha256']
    training = stable.read(Path(src['training_receipt']))
    ds = 'data/processed/netflix.bin'
    original = training['command']
    assert training['exit_code'] == 0 and original[1] == 'joint' and original[original.index('--data')+1] == ds
    assert manifest['training_data_sha256'] == ne.sha(ds)
    initial = src['model_artifact']['path']
    assert ne.sha(initial) == src['model_artifact']['sha256'] and not Path(initial+'.nbr').exists()
    graph = 'artifacts/neighbors64.bin'
    assert ne.sha(graph) == stable.read(Path('experiments/G1-residual-neighbors64.json'))['graph_artifact']['sha256']
    ref = joint.read_float(src['vector'],src['vector_sha256'])
    assert len(ref) == 4225526
    params = 'experiments/OWN-integrated-continuation-protocol-20261127.json'
    binary_hash = stable.read(Path(params))['binary_sha256']
    assert ne.sha('build/netflix') == binary_hash
    model = ROOT/'integrated.bin'
    probe = ROOT/'integrated.f32'
    cmd = ['build/netflix','integrated','--data',ds,'--graph',graph,'--init-model',initial,
           '--model',str(model),'--predictions',str(probe),'--factors','128','--iterations','5',
           '--learning-rate','.0035','--regularization','.02','--decay','.93',
           '--neighbor-rate','.003','--neighbor-regularization','.015','--fixed-epoch']
    save(PROTOCOL,dict(command=cmd,binary_sha256=binary_hash,initial_model_sha256=src['model_artifact']['sha256'],
         initial_training_receipt_sha256=src['receipt_sha256'],reference_sha256=src['vector_sha256'],
         graph_sha256=ne.sha(graph),parent_sha256=parent['selected_sha256'],
         rule='Compare the fixed five-pass endpoint to J2 using rating-support weights. Require pooled and four improved held-user folds before qualifying.'))
    with (ROOT/'train.log').open('x') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    n = 1408395
    assert any(line.startswith('epoch=5 ') for line in (ROOT/'train.log').read_text().splitlines())
    raw = np.fromfile(probe,'<f4')
    assert len(raw)==n and np.isfinite(raw).all()
    rows = ret.map_rows()
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    held,ctrl,score,w,ok = screen(parent,np.load(parent['known_vector']),raw[rows].astype(float)-ref[rows])
    rec = dict(model=__doc__,protocol_sha256=ne.sha(PROTOCOL),parent_sha256=parent['selected_sha256'],
               probe_sha256=ne.sha(probe),control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        combined = ROOT/'combined.f32'
        subprocess.run([cmd[0],'eval-integrated','--data',ds,'--model',str(model),'--graph',graph,
                       '--append-unlabeled-queries',str(ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin'),
                       '--predictions',str(combined)],check=True)
        both = np.memmap(combined,'<f4','r')
        assert len(both)==len(ref)
        np.testing.assert_array_equal(both[:n],raw)
        rec['combined_sha256'] = ne.sha(combined)
        q = joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,q,both[n:].astype(float)-ref[n:],w)
    save(RESULT,rec)


if __name__ == '__main__':
    main()
