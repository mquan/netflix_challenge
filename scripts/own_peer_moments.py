"""Match forecast residuals to labeled donors under the same peer visibility rule."""
from pathlib import Path
import importlib.util
import numpy as np
import own_cohort_calibration as cohort
import own_forecast_moments as fm
import own_peer_replay as peer
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

PARENT = Path("experiments/OWN-forecast-moments-20261127.json")
OUT = Path("artifacts/own-peer-moments-20261127")


class Design:
    def __init__(self):
        c = self.c = peer.Cohort()
        self.anchor = cohort.reference(len(c.rows))
        self.history = np.load(peer.OUT/'effects.npy',mmap_mode='r')
        self.labels = c.rows['rating'][:c.n].astype(float)
        canonical = ne.history('trainx','uidx_to_uid')
        raw = np.load(ret.QUAL/'dataset/dense-to-raw-user.npy')
        aligned = np.searchsorted(canonical,raw)
        np.testing.assert_array_equal(canonical[aligned],raw)
        self.fold = ne.user_folds(aligned[c.u])
        self.activity = np.tanh((np.log1p(np.diff(c.d['train_offsets']))-5)/1.5)
        self.mode = 1

    def block(self,rows):
        c = self.c
        refs,masks = c.masks(rows)
        mask = masks[self.mode]
        count = mask.sum(1)
        dist = abs(c.day[refs].astype(int)-c.day[rows,None])
        error = c.rows['rating'][refs].astype(float)-self.anchor[refs]
        mean = (error*mask).sum(1)/count.clip(1)
        near = mask*np.exp(-dist/30.)
        recent = (near*error).sum(1)/(0.5+near.sum(1))
        h = self.history[rows]
        updates = h[:,:,self.mode]-h[:,:,0]
        z = np.tanh(count*.5)
        lev = (self.anchor[rows]-3.5).clip(-2.5,1.5)
        act = self.activity[c.u[rows]]
        x = np.column_stack((np.ones(len(rows)),lev,act,z,z*z,z*lev,z*act,mean,recent,
                             mean*z,recent*z,mean*act,mean*lev,near.sum(1)/(1+count),
                             updates,updates*z[:,None],updates*act[:,None],abs(mean)*z))
        return x,self.anchor[rows]


def run(design_type,output,parent_path,description):
    output.mkdir(exist_ok=True)
    save(output/'protocol.json',dict(design=description))
    d = design_type()
    ix = d.c.ix
    f = d.fold[ix]
    np.testing.assert_array_equal(f,ne.user_folds(ne.history('probex','user_idxs')))
    parent = stable.read(parent_path)
    path = Path(parent['known_vector'])
    assert ne.sha(path) == parent['known_sha256']
    base = np.load(path)
    donor_rows = np.arange(d.c.n)
    def apply(rows,base,mode):
        d.mode = mode
        donor = fm.moments(d,donor_rows,d.labels)
        return fm.corrected(d,rows,base,donor)
    held,dw = apply(ix,base,1)
    ctrl = blend.metrics(base,d.labels[ix],f)
    np.testing.assert_allclose(ctrl['folds'],parent['development']['folds'],atol=1e-12,rtol=0)
    new = blend.metrics(held,d.labels[ix],f)
    ok = ret.qualifies(new,ctrl)
    rec = dict(selected='candidate' if ok else 'control', control=ctrl, candidate=new,
               parent_sha256=parent['selected_sha256'],qualifying_hashes={})
    save(output/'selection.json',rec)
    print(rec,flush=True)
    if ok:
        path = Path(parent['qualifying_vector'])
        assert ne.sha(path) == parent['selected_sha256']
        q,w = apply(np.arange(d.c.n,len(d.fold)),np.fromfile(path,'<f4').astype(float),2)
        q.astype('<f4').tofile(output/'selected.f32')
        np.save(output/'known-selected.npy',held)
        np.savez(output/'fit.npz',development=dw,qualifying=w)
        rec['qualifying_hashes']['selected'] = ne.sha(output/'selected.f32')
    save(output/'freeze.json',rec)
    if ok:
        ne.audit(output,ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(output,rec['qualifying_hashes'])


def main():
    run(Design,OUT,PARENT,'Estimate residual regression differences between donors and target forecasts, matching the peer visibility policy within each role. Development uses trainx-visible original Probe peers. Qualifying uses every available original Probe peer. Always remove the target itself. Include peer counts, observed peer residuals, recency, activity and three physically replayed history-network updates. Fixed 35% dose with absolute cap .063 and ridge .0025 per row. Require lower pooled RMSE and four better user folds.')


if __name__ == '__main__':
    main()
