"""Fit movie and user profile adjustments together on the shared K1 baseline."""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.optimize import lsq_linear
import own_movie_history_moments as movie
import own_user_scale_moments as user
import own_cohort_refits as refit
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path('artifacts/own-profile-pair-20261127')


def run(parent_path,stages,names,output):
    output.mkdir(exist_ok=True)
    save(output/'protocol.json',dict(rule='Fit the two previously frozen corrections jointly, from their common baseline. Use ridge penalty eight and bounds zero to one for each coefficient. Require lower pooled RMSE and four improved folds against each of the two individual corrections.'))
    p=stable.read(parent_path)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base=np.load(p['known_vector'])
    f=ne.user_folds(ne.history('probex','user_idxs'))
    y=ne.history('probex','ratings').astype(float)
    refs=[stable.read(stage/'freeze.json') for stage in stages]
    assert all(r['selected']=='candidate' and r['parent_sha256']==p['selected_sha256'] for r in refs)
    def load(stage,r):
        v=np.load(stage/'known-selected.npy')
        np.testing.assert_allclose(blend.metrics(v,y,f)['folds'],r['candidate']['folds'],rtol=0,atol=1e-12)
        return v-base
    x=np.column_stack([load(stage,r) for stage,r in zip(stages,refs)])
    def fit(mask):
        xx=x[mask]
        l=np.linalg.cholesky(xx.T@xx+8*np.eye(2))
        result=lsq_linear(l.T,np.linalg.solve(l,xx.T@(y-base)[mask]),bounds=(0,1))
        assert result.success
        return result.x
    held=base.copy()
    for k in range(5):
        val=f==k
        held[val]+=x[val]@fit(~val)
    held=ne.clipped(held)
    cand=blend.metrics(held,y,f)
    ok=all(ret.qualifies(cand,r['candidate']) for r in refs)
    w=fit(slice(None))
    rec=dict(selected='candidate' if ok else 'control',candidate=cand,weights=w.tolist(),order=names,
             parent_sha256=p['selected_sha256'],qualifying_hashes={})
    save(output/'selection.json',rec)
    if ok:
        qb=refit.read_float(p['qualifying_vector'],p['selected_sha256']).astype(float)
        q=qb.copy()
        for stage,r,coef in zip(stages,refs,w):
            v=refit.read_float(stage/'selected.f32',r['qualifying_hashes']['selected'])
            q+=coef*(v.astype(float)-qb)
        ne.clipped(q).astype('<f4').tofile(output/'selected.f32')
        np.save(output/'known-selected.npy',held)
        rec['qualifying_hashes']['selected']=ne.sha(output/'selected.f32')
    save(output/'freeze.json',rec)
    if ok:
        ne.audit(output,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(output,rec['qualifying_hashes'])


def main():
    assert user.PARENT==movie.PARENT
    run(movie.PARENT,[movie.OUT,user.OUT],['movie','user'],OUT)


if __name__=='__main__':
    main()
