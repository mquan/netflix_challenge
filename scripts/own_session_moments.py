"""Transfer conditional rating residuals by the structure of the user's rating session."""
from pathlib import Path
import importlib.util
import numpy as np
from gbdt_blend import load, PROBE
import own_cohort_calibration as cohort
import own_forecast_moments as fm
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT = Path("artifacts/own-session-moments-20261127")
PARENT = Path("experiments/OWN-calibration-dose-20261127.json")


def calendar(data,users,days):
    order = np.argsort(users,kind='stable')
    qoff = np.r_[0,np.bincount(users,minlength=data['users']).cumsum()]
    off = data['train_offsets']
    features = np.empty((len(users),7),'f')
    # Bound the temporary sort to a block of complete users. Keys
    # cannot cross a user's address space even at the edge of a time window.
    for start in range(0,data['users'],4096):
        end = min(start+4096,data['users'])
        count = np.diff(off[start:end+1]).astype(int)
        lo,hi = map(int,off[[start,end]])
        u = np.repeat(np.arange(end-start),count)
        key = u*65536+data['train_days'][lo:hi].astype(int)
        sorted_idx = key.argsort(kind='stable')
        key = key[sorted_idx]
        ratings = data['train_ratings'][lo:hi][sorted_idx]
        sums = np.r_[0,ratings.cumsum(dtype='i8')]
        rows = order[qoff[start]:qoff[end]]
        usr = users[rows].astype(int)-start
        qkey = usr*65536+days[rows].astype(int)
        left = np.searchsorted(key,qkey)
        right = np.searchsorted(key,qkey,side='right')
        begin = off[start:end].astype(int)[usr]-lo
        finish = begin+count[usr]
        same = right-left
        radius = np.minimum(finish,np.searchsorted(key,qkey+8))-np.maximum(begin,np.searchsorted(key,qkey-7))
        prev = np.where(left>begin,qkey-key[(left-1).clip(0,len(key)-1)],730)
        nxt = np.where(right<finish,key[right.clip(0,len(key)-1)]-qkey,730)
        usermean = (sums[finish]-sums[begin]+17.5)/(count[usr]+5)
        deviation = (sums[right]-sums[left]-usermean*same)/(same+5)
        features[rows] = np.column_stack((np.log1p(same)/4,np.log1p(radius)/5,
           (left-begin+.5*same)/np.maximum(count[usr],1),np.log1p(prev.clip(0,730))/6,
           np.log1p(nxt.clip(0,730))/6,deviation,(usermean-3.5)))
    assert np.isfinite(features).all()
    return features


class Design:
    def features(self,data,probe,queries,users):
        return calendar(data,users,np.r_[probe['day'],queries['day']])

    def __init__(self):
        path = Path('data/processed/netflix.bin')
        folder = ne.ROOT/'own-joint-cohort-source-20261126'
        manifest = stable.read(folder/'manifest.json')
        assert ne.sha(path) == manifest['training_data_sha256']
        d = load(path)
        probe = d['probe']
        q = np.fromfile(folder/'zero-queries.bin',PROBE)
        assert len(q)==2817131 and not q['rating'].any()
        self.n = len(probe)
        self.labels = probe['rating'].astype(float)
        users = np.r_[probe['user'],q['user']]
        self.x = self.features(d,probe,q,users)
        mapping = np.load(ret.QUAL/'dataset/dense-to-raw-user.npy')
        dense = ne.history('trainx','uidx_to_uid')
        ids = np.searchsorted(dense,mapping)
        np.testing.assert_array_equal(dense[ids],mapping)
        self.fold = ne.user_folds(ids[users])
        self.anchor = cohort.reference(len(users))

    def block(self,rows):
        a = self.anchor[rows]
        v = self.x[rows].astype(float)
        same,week,phase,prev,nxt,session,user = v.T
        score = (a-3.5).clip(-2.5,1.5)
        return np.column_stack((np.ones(len(rows)),score,v,score[:,None]*v,
            same*week,same*phase,phase*phase,prev*nxt,session*same,session*user,session**2,
            (same==0).astype(float),(phase==1).astype(float))),a


def run(design_type,output,parent,description):
    output.mkdir(exist_ok=True)
    save(output/'protocol.json',dict(design=description))
    d = design_type()
    ix = ret.map_rows()
    f = d.fold[ix]
    np.testing.assert_array_equal(f,ne.user_folds(ne.history('probex','user_idxs')))
    donor = fm.moments(d,np.arange(d.n),d.labels)
    p = stable.read(parent)
    known = Path(p['known_vector'])
    assert ne.sha(known)==p['known_sha256']
    base = np.load(known)
    held,w = fm.corrected(d,ix,base,donor)
    ctrl = blend.metrics(base,d.labels[ix],f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],rtol=0,atol=1e-12)
    cand = blend.metrics(held,d.labels[ix],f)
    ok = ret.qualifies(cand,ctrl)
    rec = dict(selected='candidate' if ok else 'control',candidate=cand,control=ctrl,
               parent_sha256=p['selected_sha256'],qualifying_hashes={})
    save(output/'selection.json',rec)
    if ok:
        path = Path(p['qualifying_vector'])
        assert ne.sha(path)==p['selected_sha256']
        pred,qw = fm.corrected(d,np.arange(d.n,len(d.fold)),np.fromfile(path,'<f4').astype(float),donor)
        pred.astype('<f4').tofile(output/'selected.f32')
        np.save(output/'known-selected.npy',held)
        np.savez(output/'fit.npz',development=w,qualifying=qw)
        rec['qualifying_hashes']['selected']=ne.sha(output/'selected.f32')
    save(output/'freeze.json',rec)
    if ok:
        ne.audit(output,ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(output,rec['qualifying_hashes'])


def main():
    run(Design,OUT,PARENT,'Match residual means conditional on same-day and nearby rating counts, within-profile date percentile, distances to preceding and following sessions, mean user rating, and shrinkage of same-day rating shifts. Use only the original base training ratings to construct features. Include fixed interactions with the common forecast. Exclude each user fold from donors. Fixed ridge .0025 per row, dose .35, cap .063. Require lower pooled RMSE and four improved folds.')


if __name__=='__main__':
    main()
