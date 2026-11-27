"""Fit the epoch 17-to-23 and 23-to-32 changes together on the regularization ensemble."""
from pathlib import Path

import numpy as np

import own_epoch17_export as early
import own_integrated_continuation as continuation
from own_epoch23_factor_regularization import RESULT as BASE
from own_integrated_anchor import blend, freeze, gates, joint, ne, ret, save, stable

PARENT = Path('experiments/OWN-regularization-continuation-20261127.json')
ROOT = Path('artifacts/own-epoch32-snapshot-mix-20261127')
RESULT = Path('experiments/OWN-epoch32-snapshot-mix-20261127.json')


def main():
    incumbent, base = stable.read(PARENT), stable.read(BASE)
    assert incumbent['parent_sha256'] == base['selected_sha256']
    trajectory = stable.read(Path('experiments/OWN-integrated-trajectory-20261127.json'))
    paths = [early.ROOT/'combined.f32',continuation.integrated.OUT/'combined.f32',continuation.OUT/'combined.f32']
    hashes = [ne.sha(p) for p in paths]
    assert hashes[0] == stable.read(early.RECEIPT)['combined_sha256']
    assert hashes[2] == ne.sha(Path(incumbent['qualifying_vector']).parent/'combined.f32')
    snapshots = [joint.read_float(p,h) for p,h in zip(paths,hashes)]
    n = 1408395
    assert all(len(v) == 4225526 for v in snapshots)
    for v,name,h in [(snapshots[0],'stage-0.f32',trajectory['epoch17_sha256']),
                     (snapshots[1],'stage-1.f32',trajectory['replay_epoch23_sha256'])]:
        np.testing.assert_array_equal(v[:n],joint.read_float(continuation.integrated.OUT/name,h))
    np.testing.assert_array_equal(snapshots[2][:n],joint.read_float(continuation.OUT/'epoch32.f32',incumbent['probe_sha256']))
    def features(role):
        rows = ret.map_rows() if role=='probex' else slice(n,None)
        g = gates(role)
        contrasts = [b[rows].astype(float)-a[rows] for a,b in zip(snapshots,snapshots[1:])]
        return contrasts,g,np.column_stack([d[:,None]*g for d in contrasts])
    def change(ds,g,w,mask):
        return sum(d[mask]*(g[mask]@v).clip(-.25,.5) for d,v in zip(ds,w.reshape(2,-1)))
    ds,g,x = features('probex')
    assert ne.sha(base['known_vector']) == base['known_sha256']
    b = np.load(base['known_vector'])
    y = ne.history('probex','ratings').astype(float)
    folds = ne.user_folds(ne.history('probex','user_idxs'))
    penalty = np.diag(np.tile([100]+[400]*(g.shape[1]-1),2))
    def fit(mask):
        z = x[mask]
        return np.linalg.solve(z.T@z+penalty,z.T@(y-b)[mask])
    held = b.copy()
    for k in range(5):
        val = folds==k
        held[val] = ne.clipped(b[val]+change(ds,g,fit(~val),val))
    score = blend.metrics(held,y,folds)
    w = fit(slice(None))
    ok = ret.qualifies(score,incumbent['development'])
    rec = dict(model=__doc__,parent_sha256=base['selected_sha256'],control_sha256=incumbent['selected_sha256'],
               source_sha256=hashes,development=score,control=incumbent['development'],weights=w.tolist(),accepted=bool(ok))
    if ok:
        ds,g,_ = features('qual')
        q = joint.read_float(base['qualifying_vector'],base['selected_sha256']).astype(float)
        previous = ne.clipped(q+ds[1]*(g@incumbent['weights']).clip(0,.5)).astype('<f4')
        np.testing.assert_array_equal(previous,joint.read_float(incumbent['qualifying_vector'],incumbent['selected_sha256']))
        delta = change(ds,g,w,slice(None))
        freeze(ROOT,rec,held,q,4*delta,np.array([.25]),design=lambda role: np.ones((len(q),1)))
    save(RESULT,rec)
    print(ok,score,rec.get('qualifying'))


if __name__ == '__main__':
    main()
