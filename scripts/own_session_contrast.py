"""Test the ordinal versus squared-error session factor predictions as a paired correction."""
import ctypes
import importlib.util
from pathlib import Path
import time
import numpy as np
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_session_factor as sf
import own_supported_stack as stable
from own_session_factor import save

OUT=Path('artifacts/own-session-contrast-20261127')
PARENT=Path('experiments/OWN-slate-nonlinear-pair-20261127.json')


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(rule='Add ordinal session forecast minus squared-error session forecast. Fit one weight between -0.5 and 0.5 with ridge 150 and cross-fit by user. Both arms use 48 epochs and the same query addresses. Require lower pooled RMSE and at least four improving user folds.'))
    meta=stable.read(sf.OUT/'protocol.json')
    assert meta['source_sha256']==ne.sha(Path('scripts/own_session_factor.cpp')) and meta['epochs']==48
    p=stable.read(PARENT)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base=np.load(p['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    ctrl=blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],atol=1e-12,rtol=0)
    refs=[];pred=[]
    for arm in sf.ARMS:
        root=sf.OUT/arm
        while not (root/'selection.json').is_file():
            time.sleep(15)
        r=stable.read(root/'selection.json')
        assert r['own_trained'] and r['arm']==arm and ne.sha(root/'probex.npy')==r['probex_sha256']
        refs.append(r)
        pred.append(np.load(root/'probex.npy').astype(float).clip(1,5))
    x=pred[1]-pred[0]
    def fit(mask):
        v=x[mask]
        return float(np.clip(v@(y-base)[mask]/(v@v+150),-.5,.5))
    held=base.copy()
    for k in range(5):
        val=f==k
        held[val]+=fit(~val)*x[val]
    held=ne.clipped(held)
    cand=blend.metrics(held,y,f)
    ok=ret.qualifies(cand,ctrl)
    w=fit(slice(None))
    rec=dict(selected='candidate' if ok else 'control',candidate=cand,control=ctrl,weight=w,
             arms=refs,parent_sha256=p['selected_sha256'],qualifying_hashes={})
    save(OUT/'selection.json',rec)
    if ok:
        lib=ctypes.CDLL(str((sf.OUT/'session.dylib').resolve()))
        lib.session_fit.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*8
        lib.session_fit.restype=None
        qs=[]
        for arm,r in zip(sf.ARMS,refs):
            if r['selected']=='candidate':
                root=sf.OUT/arm
                while not (root/'freeze.json').is_file():
                    time.sleep(30)
                v=np.load(root/'qual.npy')
                frozen=stable.read(root/'freeze.json')
                assert ne.sha(root/'selected.f32')==frozen['qualifying_hashes']['selected']
            else:
                root=OUT/arm
                root.mkdir(exist_ok=True)
                v=sf.forecast(lib,'qual',arm,root)
            qs.append(v.astype(float).clip(1,5))
        path=Path(p['qualifying_vector'])
        assert ne.sha(path)==p['selected_sha256']
        qb=np.fromfile(path,'<f4').astype(float)
        ne.clipped(qb+w*(qs[1]-qs[0])).astype('<f4').tofile(OUT/'selected.f32')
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
