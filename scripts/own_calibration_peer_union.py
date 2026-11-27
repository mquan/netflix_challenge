"""Add the separately frozen similar-movie peer update to the grouped calibration ensemble."""
from pathlib import Path
import importlib.util
import numpy as np
import own_calibration_groups as groups
import own_peer_geometry_moments as peer
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path('artifacts/own-calibration-peer-union-20261127')


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(rule='Add the fixed, unscaled peer-geometry update to the group-weighted factor calibration ensemble. Admit only if pooled RMSE and four held-user folds improve against each component.'))
    r=stable.read(groups.OUT/'freeze.json')
    s=stable.read(peer.OUT/'freeze.json')
    base=stable.read(peer.PARENT)
    assert r['selected']==s['selected']=='candidate'
    assert s['parent_sha256']==base['selected_sha256']
    p=groups.read(groups.PARENT)
    assert p['parent_sha256']==s['parent_sha256'] and p['selected_sha256']==r['parent_sha256']
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    def role(is_known):
        vectors=[]
        for root,rec in [(groups.OUT,r),(peer.OUT,s)]:
            if is_known:
                v=np.load(root/'known-selected.npy')
                np.testing.assert_allclose(blend.metrics(v,y,f)['folds'],rec['candidate']['folds'],atol=1e-12,rtol=0)
            else:
                path=root/'selected.f32'
                assert ne.sha(path)==rec['qualifying_hashes']['selected']
                v=np.fromfile(path,'<f4').astype(float)
            vectors.append(v)
        path=Path(base['known_vector'] if is_known else base['qualifying_vector'])
        assert ne.sha(path)==base['known_sha256' if is_known else 'selected_sha256']
        b=np.load(path) if is_known else np.fromfile(path,'<f4').astype(float)
        return ne.clipped(vectors[0]+(vectors[1]-b))
    held=role(True);cand=blend.metrics(held,y,f)
    ok=all(ret.qualifies(cand,rec['candidate']) for rec in (r,s))
    result=dict(selected='candidate' if ok else 'control',candidate=cand,control=r['candidate'],
                parent_sha256=r['qualifying_hashes']['selected'],peer_sha256=s['qualifying_hashes']['selected'],
                peer_parent_sha256=s['parent_sha256'],qualifying_hashes={})
    save(OUT/'selection.json',result)
    if ok:
        role(False).astype('<f4').tofile(OUT/'selected.f32');np.save(OUT/'known-selected.npy',held)
        result['qualifying_hashes']['selected']=ne.sha(OUT/'selected.f32')
    save(OUT/'freeze.json',result)
    if ok:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(OUT,result['qualifying_hashes'])


if __name__=='__main__':
    main()
