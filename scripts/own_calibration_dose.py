"""Estimate a common extra dose of both frozen distribution calibration updates."""
from pathlib import Path
import importlib.util
import numpy as np
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT = Path("artifacts/own-calibration-dose-20261127")
RECEIPTS = [Path("experiments",name+"-20261127.json") for name in
            ("OWN-cohort-calibration","OWN-forecast-moments","OWN-peer-moments")]


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(design="Fit one incremental multiplier for the sum of frozen forecast and peer calibration updates. Estimate it independently in each training user fold with a ridge penalty 25, bounded at [0,1]. Use the minimum training-fold multiplier for a held fold and the minimum of all five for qualifying. Require four improved development folds and a lower pooled RMSE. Development predictions are exploratory and non-nested."))
    a,b,c = map(stable.read,RECEIPTS)
    assert a['selected_sha256'] == b['parent_sha256'] and b['selected_sha256'] == c['parent_sha256']
    def vector(r,role):
        p = Path(r['known_vector' if role=='known' else 'qualifying_vector'])
        assert ne.sha(p) == r['known_sha256' if role=='known' else 'selected_sha256']
        return np.load(p) if role=='known' else np.fromfile(p,'<f4').astype(float)
    base = vector(c,'known')
    delta = base-vector(a,'known')
    y = ne.history('probex','ratings').astype(float)
    f = ne.user_folds(ne.history('probex','user_idxs'))
    w = []
    for k in range(5):
        mask = f==k
        v = delta[mask]
        w.append(float(np.clip(v@(y-base)[mask]/(v@v+25),0,1)))
    held = base.copy()
    for k in range(5):
        mask = f==k
        held[mask] += min(w[:k]+w[k+1:])*delta[mask]
    held = ne.clipped(held)
    ctrl = blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],c['development']['folds'],rtol=0,atol=1e-12)
    cand = blend.metrics(held,y,f)
    ok = ret.qualifies(cand,ctrl)
    rec = dict(selected='candidate' if ok else 'control', candidate=cand, control=ctrl,
               fold_weights=w, weight=min(w), parent_sha256=c['selected_sha256'], qualifying_hashes={})
    save(OUT/'selection.json',rec)
    if ok:
        q = vector(c,'qual')
        ne.clipped(q+min(w)*(q-vector(a,'qual'))).astype('<f4').tofile(OUT/'selected.f32')
        rec['qualifying_hashes']['selected'] = ne.sha(OUT/'selected.f32')
        np.save(OUT/'known-selected.npy',held)
    save(OUT/'freeze.json',rec)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(OUT,rec['qualifying_hashes'])


if __name__ == '__main__':
    main()
