"""Test an independent J1 contribution after the integrated model's activity correction."""
from pathlib import Path
import importlib.util
import numpy as np
import own_integrated_activity as activity
from own_integrated_activity import blend, contexts, joint, ne, ret, save, stable

ROOT = Path('artifacts/own-integrated-anchor-20261127')
RESULT = Path('experiments/OWN-integrated-anchor-20261127.json')


def gates(role):
    c = contexts(role,'trainx')
    return np.column_stack((np.ones(len(c)),c))


def screen(p,base,d,design=gates):
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    g=design('probex')
    x=d[:,None]*g
    def fit(mask):
        z=x[mask]
        return np.linalg.solve(z.T@z+np.diag([100]+[400]*(x.shape[1]-1)),z.T@(y-base)[mask])
    held=base.copy()
    for k in range(5):
        val=f==k
        held[val]+=d[val]*(g[val]@fit(~val)).clip(-.25,.25)
    held=ne.clipped(held)
    ctrl=blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],atol=1e-12,rtol=0)
    score=blend.metrics(held,y,f)
    ok=ret.qualifies(score,ctrl)
    w=fit(slice(None))
    return held,ctrl,score,w,ok


def freeze(root,rec,held,q,delta,w,design=gates):
    root.mkdir(exist_ok=True)
    g=design('qual')
    path=root/'selected.f32'
    ne.clipped(q+delta*(g@w).clip(-.25,.25)).astype('<f4').tofile(path)
    np.save(root/'known-selected.npy',held)
    hashes=dict(selected=ne.sha(path))
    rec.update(qualifying_hashes=hashes,selected_sha256=hashes['selected'],qualifying_vector=str(path),
               known_vector=str(root/'known-selected.npy'),known_sha256=ne.sha(root/'known-selected.npy'))
    save(root/'freeze.json',rec)
    stored=joint.read_float(path,hashes['selected'])
    for start in range(0,len(q),4096):
        sl=slice(start,start+4096)
        np.testing.assert_array_equal(stored[sl],ne.clipped(q[sl]+delta[sl]*(g[sl]@w).clip(-.25,.25)).astype('<f4'))
    ne.audit(root,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    verifier=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    rec.update(qualifying=verifier.verify_audit(root,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)


def main(trajectory=False):
    from own_resumed_factors import OUT
    root=ROOT
    result=RESULT
    parent=activity.RESULT
    if trajectory:
        root=Path('artifacts/own-activity-trajectory-20261127')
        result=Path('experiments/OWN-activity-trajectory-20261127.json')
        parent=Path('experiments/OWN-integrated-activity-epoch23-20261127.json')
    p=stable.read(parent)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base=np.load(p['known_vector'])
    src=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs']['J1-joint64']
    selected=stable.read(OUT/'selection.json')['arms']['I2R']
    assert selected['anchor']=='J1-joint64'
    raw=joint.read_float(src['vector'],selected['reference_sha256'])
    rows=ret.map_rows()
    if trajectory:
        traj=stable.read(Path('experiments/OWN-integrated-trajectory-20261127.json'))
        older=joint.read_float(OUT/'stage-0.f32',traj['epoch17_sha256'])
        newer=joint.read_float(OUT/'stage-1.f32',traj['replay_epoch23_sha256'])
        d=newer[rows].astype(float)-older[rows]
    else:
        d=raw[rows].astype(float)-base
    held,ctrl,score,w,ok=screen(p,base,d)
    name='Activity-weighted change from epochs 17 to 23' if trajectory else 'Independent signed J1 correction by training user and movie support'
    rec=dict(model=name,parent_sha256=p['selected_sha256'],
             reference_sha256=selected['reference_sha256'],control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        root.mkdir(exist_ok=True)
        q=joint.read_float(p['qualifying_vector'],p['selected_sha256']).astype(float)
        if trajectory:
            import own_epoch17_export as epoch17
            first=joint.read_float(epoch17.ROOT/'combined.f32',stable.read(epoch17.RECEIPT)['combined_sha256'])
            last=np.memmap(OUT/'combined.f32','<f4','r')
            n=len(newer)
            np.testing.assert_array_equal(last[:n],newer)
            np.testing.assert_array_equal(first[:n],older)
            delta=last[n:].astype(float)-first[n:]
            ordinal=stable.read(epoch17.early.PARENT)
            ancestor=joint.read_float(ordinal['qualifying_vector'],traj['parent_sha256']).astype(float)
            v,w_old=traj['weights']
            replay=ne.clipped(ancestor+v*(last[n:].astype(float)-raw[n:])+w_old*delta)
            np.testing.assert_array_equal(replay.astype('<f4'),joint.read_float(traj['qualifying_vector'],traj['selected_sha256']))
        else:
            delta=raw[1408395:].astype(float)-q
        freeze(root,rec,held,q,delta,w)
    save(result,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory",action="store_true")
    main(parser.parse_args().trajectory)
