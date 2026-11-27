"""Calibrate forecast residuals conditional on the shape of CF96 star probabilities."""
from pathlib import Path
import importlib.util
import numpy as np
import own_forecast_moments as fm
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_peer_cf as cf
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

PARENT = Path("experiments/OWN-peer-moments-20261127.json")
OUT = Path("artifacts/own-star-shape-20261127")


class Design:
    def __init__(self,ix,n):
        path = cf.OUT/'probabilities.npy'
        manifest = stable.read(cf.OUT/'manifest.json')
        assert manifest['shared_checkpoint'] == 'trainx CF96 epoch 95'
        assert not manifest['qualifying_labels_read'] and not manifest['trained_query_rows_used_as_targets']
        assert ne.sha(path) == manifest['probabilities_sha256']
        self.p = np.load(path,mmap_mode='r')
        self.n = n
        self.fold = np.full(len(self.p),-1,dtype='i1')
        self.fold[ix] = ne.user_folds(ne.history('probex','user_idxs'))
        self.fold[n:] = ne.user_folds(ne.history('qual','user_idxs'))
        self.mode = 1

    def block(self,rows):
        p = self.p[rows,self.mode].astype(float)
        assert np.isfinite(p).all() and (p>=0).all() and (abs(p.sum(1)-1)<.002).all()
        p /= p.sum(axis=1,keepdims=True)
        x = np.arange(1,6)-3
        mu = p@x
        center = x-mu[:,None]
        var = (p*center**2).sum(1)
        skew = (p*center**3).sum(1)
        extreme = p[:,0]+p[:,-1]
        entropy = -(p*np.log(p.clip(1e-8))).sum(1)
        bimodal = np.sqrt(p[:,0]*p[:,-1])
        features = np.column_stack((np.ones(len(rows)),mu,mu**2,mu**3,var,skew,extreme,
                                   entropy,bimodal,p[:,2],p[:,1]-p[:,3],mu*var,
                                   mu*entropy,mu*extreme,var*skew,var**2))
        return features,mu+3


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(design="Use a common 96-factor ordinal model under native peer visibility. Match labeled donor and unlabeled target residuals conditional on star-probability variance, skew, endpoint mass, entropy and mean interactions. Donors are exclusively ProbeX targets held out of CF96 training. Exclude the target user fold. Ridge 0.0025 per row, dose 0.35 and maximum absolute change 0.063. Require lower pooled RMSE and four improving held-user folds."))
    ix = ret.map_rows()
    n = 1408395
    d = Design(ix,n)
    y = ne.history('probex','ratings').astype(float)
    f = d.fold[ix]
    assert f.min() == 0 and f.max() == 4
    donor = fm.moments(d,ix,y)
    parent = stable.read(PARENT)
    known = Path(parent['known_vector'])
    assert ne.sha(known) == parent['known_sha256']
    base = np.load(known)
    held,w = fm.corrected(d,ix,base,donor)
    ctrl = blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],parent['development']['folds'],atol=1e-12,rtol=0)
    new = blend.metrics(held,y,f)
    ok = ret.qualifies(new,ctrl)
    rec = dict(selected='candidate' if ok else 'control',control=ctrl,candidate=new,
               parent_sha256=parent['selected_sha256'],qualifying_hashes={})
    save(OUT/'selection.json',rec)
    print(rec,flush=True)
    if ok:
        path = Path(parent['qualifying_vector'])
        assert ne.sha(path) == parent['selected_sha256']
        d.mode = 2
        pred,qw = fm.corrected(d,np.arange(n,len(d.fold)),np.fromfile(path,'<f4').astype(float),donor)
        pred.astype('<f4').tofile(OUT/'selected.f32')
        np.save(OUT/'known-selected.npy',held)
        np.savez(OUT/'fit.npz',development=w,qualifying=qw)
        rec['qualifying_hashes']['selected'] = ne.sha(OUT/'selected.f32')
    save(OUT/'freeze.json',rec)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(OUT,rec['qualifying_hashes'])


if __name__ == '__main__':
    main()
