"""Test the frozen four-family update on the peer-calibrated ensemble."""
from pathlib import Path
import importlib.util
import numpy as np
import own_cohort_refits as refit
import own_joint_masked as joint
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT = Path("artifacts/own-peer-joint-union-20261127")
BASE = Path("experiments/OWN-forecast-moments-20261127.json")
PEER = Path("experiments/OWN-peer-moments-20261127.json")


def main():
    OUT.mkdir(exist_ok=True)
    base, peer = map(stable.read,(BASE,PEER))
    assert peer['parent_sha256'] == base['selected_sha256']
    src = stable.read(Path('experiments/OWN-joint-masked-selection-20261127.json'))
    dep = stable.read(Path('experiments/OWN-moments-refits-selection-20261127.json'))['joint']
    assert dep['parent_sha256'] == base['selected_sha256']
    assert ne.sha(joint.JOINT/'known-selected.npy') == src['parent_known_sha256']
    y = ne.history('probex','ratings')
    f = ne.user_folds(ne.history('probex','user_idxs'))
    def known(r):
        p = Path(r['known_vector'])
        assert ne.sha(p) == r['known_sha256']
        return np.load(p)
    old,cur = map(known,(base,peer))
    proposed = np.load(joint.OUT/'known-selected.npy')
    np.testing.assert_allclose(blend.metrics(proposed,y,f)['folds'],src['candidate']['folds'],atol=1e-12,rtol=0)
    # Preserve the complete already-frozen four-family correction at its original dose.
    held = ne.clipped(cur+(proposed-old))
    cand = blend.metrics(held,y,f)
    control = blend.metrics(cur,y,f)
    ok = ret.qualifies(cand,control) and ret.qualifies(cand,src['candidate'])
    rec = dict(rule='Apply the two frozen corrections at unit dose. Require lower pooled RMSE and improvement on at least four user folds against each parent.', selected='candidate' if ok else 'control',
               candidate=cand, peer_control=control, joint_control=src['candidate'],
               peer_sha256=peer['selected_sha256'], qualifying_hashes={})
    save(OUT/'selection.json',rec)
    if ok:
        np.save(OUT/'known-selected.npy',held)
        q = refit.await_freeze(joint.OUT).astype(float)
        def prediction(r):
            return refit.read_float(r['qualifying_vector'],r['selected_sha256']).astype(float)
        frozen = ne.clipped(prediction(peer)+(q-prediction(base)))
        frozen.astype('<f4').tofile(OUT/'selected.f32')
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
