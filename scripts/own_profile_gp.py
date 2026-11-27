"""Test the replayed implicit Gaussian process on the profile-calibrated K1 ensemble."""
from pathlib import Path
import importlib.util
import numpy as np
import own_gp_contrast as gp
import own_cohort_refits as refit
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path('artifacts/own-profile-gp-20261127')
PARENT=Path('experiments/OWN-profile-pair-20261127.json')


def main():
    OUT.mkdir(exist_ok=True)
    source=stable.read(gp.OUT/'freeze.json')
    parent=stable.read(PARENT)
    arm=source['arms'][source['selected']]
    assert source['selected']=='GP-implicit-outputs'
    save(OUT/'protocol.json',dict(rule='Fit the previously selected implicit-kernel GP correction against profile-calibrated K1 with penalty 100, bounded [0,1]. Require lower pooled and four improved user folds.',parent_sha256=parent['selected_sha256']))
    manifest=stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')
    entry=manifest['models'][arm['reference']]
    anchor=refit.read_float(entry['vector'],entry['vector_sha256'])
    raw=np.memmap(gp.OUT/'gp.1.f32','<f4','r')
    orig=refit.read_float(arm['original'],arm['sha256'])
    n=len(orig)
    np.testing.assert_array_equal(raw[:n],orig)
    np.testing.assert_array_equal(np.memmap(gp.OUT/'gp.base.f32','<f4','r'),anchor)
    assert len(raw)==len(anchor)==n+2817131
    prior=stable.read(gp.PARENT)
    qb=refit.read_float(prior['qualifying_vector'],prior['selected_sha256'])
    delta=raw[n:].astype(float)-anchor[n:]
    solo=refit.read_float(gp.OUT/'selected.f32',source['qualifying_hashes']['selected'])
    np.testing.assert_array_equal(ne.clipped(qb.astype(float)+arm['weight']*delta).astype('<f4'),solo)
    ix=ret.map_rows()
    x=orig[ix].astype(float)-anchor[ix]
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    base=np.load(parent['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    ctrl=blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],parent['development']['folds'],rtol=0,atol=1e-12)
    def fit(mask):
        xx=x[mask]
        return float(np.clip(xx@(y-base)[mask]/(xx@xx+100),0,1))
    held=base.copy()
    for k in range(5):
        val=f==k
        held[val]+=fit(~val)*x[val]
    held=ne.clipped(held)
    cand=blend.metrics(held,y,f)
    ok=ret.qualifies(cand,ctrl)
    w=fit(slice(None))
    rec=dict(selected='candidate' if ok else 'control',candidate=cand,control=ctrl,weight=w,
             parent_sha256=parent['selected_sha256'],qualifying_hashes={})
    save(OUT/'selection.json',rec)
    if ok:
        qb=refit.read_float(parent['qualifying_vector'],parent['selected_sha256'])
        ne.clipped(qb.astype(float)+w*delta).astype('<f4').tofile(OUT/'selected.f32')
        np.save(OUT/'known-selected.npy',held)
        rec['qualifying_hashes']['selected']=ne.sha(OUT/'selected.f32')
    save(OUT/'freeze.json',rec)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(OUT,rec['qualifying_hashes'])


if __name__=='__main__':
    main()
