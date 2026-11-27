"""Cross-fit incremental weights for three disjoint groups of frozen calibration changes."""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.optimize import lsq_linear
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path('artifacts/own-calibration-groups-20261127')
PARENT='factor-coordinate-moments'
GROUPS=[('cohort-calibration','calibration-dose'),('k1-session','profile-pair'),
        ('profile-gp',PARENT)]


def read(name):
    return stable.read(Path('experiments','OWN-'+name+'-20261127.json'))


def vector(name,known):
    r=read(name)
    p=Path(r['known_vector' if known else 'qualifying_vector'])
    assert ne.sha(p)==r['known_sha256' if known else 'selected_sha256']
    return np.load(p) if known else np.fromfile(p,'<f4').astype(float)


def run(parent_name, groups, output, rule):
    output.mkdir(exist_ok=True)
    save(output/'protocol.json',dict(groups=groups,rule=rule))
    parent=read(parent_name)
    base=vector(parent_name,True)
    x=np.column_stack([vector(b,True)-vector(a,True) for a,b in groups])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    ctrl=blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],parent['development']['folds'],rtol=0,atol=1e-12)
    fits=[]
    for k in range(5):
        mask=f==k
        z=x[mask]
        l=np.linalg.cholesky(z.T@z+12*np.eye(len(groups)))
        ans=lsq_linear(l.T,np.linalg.solve(l,z.T@(y-base)[mask]),bounds=(-.35,.75))
        assert ans.success
        fits.append(ans.x)
    fits=np.array(fits)
    held=base.copy()
    for k in range(5):
        mask=f==k
        held[mask]+=x[mask]@np.median(np.delete(fits,k,axis=0),axis=0)
    held=ne.clipped(held)
    cand=blend.metrics(held,y,f)
    ok=ret.qualifies(cand,ctrl)
    w=np.median(fits,axis=0)
    rec=dict(selected='candidate' if ok else 'control',control=ctrl,candidate=cand,
             weights=w.tolist(),fold_weights=fits.tolist(),parent_sha256=parent['selected_sha256'],qualifying_hashes={})
    save(output/'selection.json',rec)
    if ok:
        q=vector(parent_name,False)
        for (a,b),coef in zip(groups,w):
            q+=coef*(vector(b,False)-vector(a,False))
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
    run(PARENT, GROUPS, OUT, 'Sum disjoint increments from three calibration periods. Exclude the K1 and GP model additions. Learn an additional weight per increment using ridge 12 per independent user fold, bounded from -0.35 to 0.75. For each held fold take the componentwise median of training-fold fits. Use the median of all five for qualifying. Require lower pooled error and four improved folds.')


if __name__=='__main__':
    main()
