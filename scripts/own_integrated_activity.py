"""Modulate the strength of the epoch-17 correction by rating support."""
from pathlib import Path
import importlib.util
import numpy as np
import own_epoch17_export as previous
from own_bayes_activity import contexts
from own_integrated_snapshot import inputs, joint, ne, ret, save, stable
from own_early_integrated import blend

ROOT = Path('artifacts/own-integrated-activity-20261127')
RESULT = Path('experiments/OWN-integrated-activity-20261127.json')


def main():
    incumbent=stable.read(previous.RECEIPT)
    parent,_,arm,base,anchor,older,_,y,folds=inputs()
    assert incumbent['parent_sha256']==parent['selected_sha256']
    # The integrated model uses the original rating history for both query roles.
    def design(role):
        c=contexts(role,'trainx')
        return np.column_stack((np.ones(len(c)),c))
    d=older-anchor
    g=design('probex')
    x=d[:,None]*g
    def fit(mask):
        z=x[mask]
        return np.linalg.solve(z.T@z+np.diag([100,400,400,400]),z.T@(y-base)[mask])
    held=base.copy()
    for k in range(5):
        mask=folds==k
        held[mask]+=d[mask]*(g[mask]@fit(~mask)).clip(0,1)
    held=ne.clipped(held)
    score=blend.metrics(held,y,folds)
    ok=ret.qualifies(score,incumbent['development'])
    w=fit(slice(None))
    rec=dict(model='Epoch-17 integrated correction weighted by user and movie rating counts',
             parent_sha256=parent['selected_sha256'],incumbent_sha256=incumbent['selected_sha256'],
             control=incumbent['development'],development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        ROOT.mkdir(exist_ok=True)
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        ref=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs'][arm['anchor']]
        anchor=joint.read_float(ref['vector'],arm['reference_sha256'])[1408395:]
        raw=joint.read_float(previous.ROOT/'combined.f32',incumbent['combined_sha256'])[1408395:]
        delta=raw.astype(float)-anchor
        np.testing.assert_array_equal(ne.clipped(q+incumbent['weight']*delta).astype('<f4'),
                                      joint.read_float(incumbent['qualifying_vector'],incumbent['selected_sha256']))
        g=design('qual')
        path=ROOT/'selected.f32'
        ne.clipped(q+delta*(g@w).clip(0,1)).astype('<f4').tofile(path)
        np.save(ROOT/'known-selected.npy',held)
        hashes=dict(selected=ne.sha(path))
        rec.update(selected_sha256=hashes['selected'],qualifying_hashes=hashes,qualifying_vector=str(path),
                   known_vector=str(ROOT/'known-selected.npy'),known_sha256=ne.sha(ROOT/'known-selected.npy'))
        save(ROOT/'freeze.json',rec)
        frozen=joint.read_float(path,hashes['selected'])
        for i in range(0,len(q),4096):
            sl=slice(i,i+4096)
            np.testing.assert_array_equal(frozen[sl],ne.clipped(q[sl]+delta[sl]*(g[sl]@w).clip(0,1)).astype('<f4'))
        ne.audit(ROOT,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rec.update(qualifying=mod.verify_audit(ROOT,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)
    save(RESULT,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    main()
