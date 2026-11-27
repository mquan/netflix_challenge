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


def main():
    p=stable.read(activity.RESULT)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base=np.load(p['known_vector'])
    src=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs']['J1-joint64']
    from own_resumed_factors import OUT
    selected=stable.read(OUT/'selection.json')['arms']['I2R']
    assert selected['anchor']=='J1-joint64'
    raw=joint.read_float(src['vector'],selected['reference_sha256'])
    d=raw[ret.map_rows()].astype(float)-base
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    g=gates('probex')
    x=d[:,None]*g
    def fit(mask):
        z=x[mask]
        return np.linalg.solve(z.T@z+np.diag([100,400,400,400]),z.T@(y-base)[mask])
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
    rec=dict(model='Independent signed J1 correction by training user and movie support',parent_sha256=p['selected_sha256'],
             reference_sha256=selected['reference_sha256'],control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        ROOT.mkdir(exist_ok=True)
        q=joint.read_float(p['qualifying_vector'],p['selected_sha256']).astype(float)
        delta=raw[1408395:].astype(float)-q
        g=gates('qual')
        path=ROOT/'selected.f32'
        ne.clipped(q+delta*(g@w).clip(-.25,.25)).astype('<f4').tofile(path)
        np.save(ROOT/'known-selected.npy',held)
        hashes=dict(selected=ne.sha(path))
        rec.update(qualifying_hashes=hashes,selected_sha256=hashes['selected'],qualifying_vector=str(path),
                   known_vector=str(ROOT/'known-selected.npy'),known_sha256=ne.sha(ROOT/'known-selected.npy'))
        save(ROOT/'freeze.json',rec)
        stored=joint.read_float(path,hashes['selected'])
        for start in range(0,len(q),4096):
            sl=slice(start,start+4096)
            np.testing.assert_array_equal(stored[sl],ne.clipped(q[sl]+delta[sl]*(g[sl]@w).clip(-.25,.25)).astype('<f4'))
        ne.audit(ROOT,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        verifier=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        rec.update(qualifying=verifier.verify_audit(ROOT,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)
    save(RESULT,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    main()
