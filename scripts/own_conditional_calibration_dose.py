"""Test whether the appropriate strength of the four frozen corrections varies by history support."""
from pathlib import Path
import importlib.util
import numpy as np
import own_calibration_groups as groups

OUT = Path('artifacts/own-conditional-calibration-dose-20261127')
START = 'local-calibration-weights'
PARENT = 'ordinal-peer-affinity'
STAGES = [START,'similar-history','dated-neighbors','cosine-affinity',PARENT]
RECEIPT = Path('experiments/OWN-conditional-calibration-dose-20261127.json')


def strata(phase):
    train = 'trainx' if phase=='probex' else 'fulltrain'
    count = groups.ne.history(train,'user_cnts')[groups.ne.history(phase,'user_idxs')]
    pop = groups.ne.history(train,'item_cnts')[groups.ne.history(phase,'item_idxs')]
    return 2*np.searchsorted([64,256],count)+(pop>5000).astype(int)


def main():
    OUT.mkdir(exist_ok=True)
    for a,b in zip(STAGES,STAGES[1:]):
        assert groups.read(a)['selected_sha256']==groups.read(b)['parent_sha256']
    groups.save(OUT/'protocol.json',dict(rule='Fit one extra weight on the sum of four verified corrections within each of six fixed activity/popularity strata. Use ridge 12 per training fold plus four local ridge units, shrinking each stratum toward the fold-wide weight. Bound at [-0.35,0.75] and use median training-fold weights. Require pooled and four fold improvements.'))
    b=groups.vector(PARENT,True)
    d=b-groups.vector(START,True)
    y=groups.ne.history('probex','ratings').astype(float)
    f=groups.ne.user_folds(groups.ne.history('probex','user_idxs'))
    g=strata('probex')
    fits=[]
    for i in range(5):
        ix=f==i
        z=d[ix]; e=(y-b)[ix]
        prior=np.clip((z@e)/(z@z+12),-.35,.75)
        cross=np.bincount(g[ix],weights=z*e,minlength=6)
        gram=np.bincount(g[ix],weights=z*z,minlength=6)
        fits.append(np.clip((cross+4*prior)/(gram+4),-.35,.75))
    fits=np.array(fits)
    pred=b.copy()
    for i in range(5):
        ix=f==i
        pred[ix]+=np.median(np.delete(fits,i,axis=0),axis=0)[g[ix]]*d[ix]
    pred=groups.ne.clipped(pred)
    ctrl=groups.blend.metrics(b,y,f)
    np.testing.assert_allclose(ctrl['folds'],groups.read(PARENT)['development']['folds'],rtol=0,atol=1e-12)
    cand=groups.blend.metrics(pred,y,f)
    weights=np.median(fits,axis=0)
    ok=groups.ret.qualifies(cand,ctrl)
    rec=dict(selected='candidate' if ok else 'control',candidate=cand,control=ctrl,weights=weights.tolist(),
             parent_sha256=groups.read(PARENT)['selected_sha256'],qualifying_hashes={})
    groups.save(OUT/'selection.json',rec)
    if ok:
        q=groups.vector(PARENT,False)
        initial=groups.vector(START,False)
        dest=OUT/'selected.f32'
        group=strata('qual')
        groups.ne.clipped(q+weights[group]*(q-initial)).astype('<f4').tofile(dest)
        np.save(OUT/'known-selected.npy',pred)
        rec['qualifying_hashes']['selected']=groups.ne.sha(dest)
    groups.save(OUT/'freeze.json',rec)
    if not ok:
        groups.save(RECEIPT,rec)
        return
    groups.ne.audit(OUT,groups.ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',groups.ne.RANK/'evaluate.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    score=mod.verify_audit(OUT,rec['qualifying_hashes'])['selected']
    frozen=np.memmap(dest,'<f4','r')
    for k in range(6):
        ix=group==k
        rebuilt=groups.ne.clipped(q[ix]+weights[k]*(q[ix]-initial[ix]))
        np.testing.assert_array_equal(rebuilt.astype('<f4'),frozen[ix])
    groups.save(RECEIPT,dict(model='Activity-dependent weights for four calibration changes',development=cand,
                 qualifying=score,parent_sha256=rec['parent_sha256'],selected_sha256=rec['qualifying_hashes']['selected'],
                 qualifying_vector=str(dest),known_vector=str(OUT/'known-selected.npy'),
                 known_sha256=groups.ne.sha(OUT/'known-selected.npy'),weights=rec['weights'],
                 reconstructed_rows=len(q),different_float32_values=0))


if __name__=='__main__':
    main()
