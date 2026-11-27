"""Freeze the remaining neural and Bayesian corrections on the latest verified ensemble."""
from pathlib import Path
import importlib.util
import numpy as np
import own_cohort_refits as joint
import own_masked_family_screen as masked
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path('artifacts/own-pending-three-20261127')
PARENT=Path('experiments/OWN-slate-nonlinear-pair-20261127.json')


def masked_qual(source):
    rec=stable.read(masked.OUT/'freeze.json')
    assert rec['selection']==source
    arm=source['arms']['A2e']
    raw=joint.read_float(masked.OUT/'A2e/model.f32',rec['model_sha256'])
    folder=ret.QUAL/arm['reference']
    anchor=joint.read_float(folder/'model.f32',stable.read(folder/'report.json')['predictions_sha256'])
    delta=raw.astype(float)-anchor
    prior=stable.read(masked.PARENT)
    base=joint.read_float(prior['qualifying_vector'],prior['selected_sha256'])
    selected=joint.read_float(masked.OUT/'selected.f32',rec['qualifying_hashes']['selected'])
    np.testing.assert_array_equal(ne.clipped(base.astype(float)+arm['weight']*delta).astype('<f4'),selected)
    return delta


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(rule='First fit the A2e transformer correction, then refit its weight jointly with mean(B3,B4) minus B2 and P4C minus C7. Each stage uses the latest verified parent and ridge 100 with weights from zero to one. Require lower pooled and four improved held-user folds against the last admitted stage. Freeze both decisions before qualifying outputs.'))
    p=stable.read(PARENT)
    src=joint.inputs()
    ix=ret.map_rows()
    d=joint.development(src,ix)
    source=stable.read(Path('experiments/OWN-masked-family-selection-20261127.json'))
    assert source['selected']=='A2e'
    arm=source['arms']['A2e']
    mr,label=masked.reference('A2e',ix)
    assert arm['reference']==label
    d['masked']=joint.read_float(masked.bayes.BANK/'076.f32',arm['column_sha256'])[ix].astype(float)-mr
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base=np.load(p['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    ctrl=blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],atol=1e-12,rtol=0)
    admitted=[]
    names=[]
    for stage,extra in [('masked',['masked']),('joint',['bayes','rbm'])]:
        cols=names+extra
        x=np.column_stack([d[k] for k in cols])
        held=base.copy()
        for k in range(5):
            val=f==k
            held[val]+=x[val]@joint.fit(x[~val],(y-base)[~val])
        held=ne.clipped(held)
        cand=blend.metrics(held,y,f)
        ok=ret.qualifies(cand,ctrl)
        w=joint.fit(x,y-base)
        rec=dict(selected='candidate' if ok else 'control',control=ctrl,candidate=cand,columns=cols,weights=w.tolist(),
                 parent_sha256=p['selected_sha256'],qualifying_hashes={})
        out=OUT/stage;out.mkdir(exist_ok=True)
        save(out/'selection.json',rec)
        if ok:
            np.save(out/'known-selected.npy',held)
            rec['known_sha256']=ne.sha(out/'known-selected.npy')
            admitted.append((out,rec))
            ctrl=cand;names=cols
    save(OUT/'development.json',dict(selected=names,stages=[out.name for out,_ in admitted]))
    del x,d,held,base,y,ix,mr,f
    qb=joint.read_float(p['qualifying_vector'],p['selected_sha256']).astype(float)
    qual={}
    for out,rec in admitted:
        if 'masked' in rec['columns'] and 'masked' not in qual:
            joint.await_freeze(masked.OUT)
            qual['masked']=masked_qual(source)
        if 'bayes' in rec['columns']:
            z=joint.qualifying(['bayes','rbm'],src)
            qual.update(bayes=z[:,0],rbm=z[:,1])
        x=np.column_stack([qual[k] for k in rec['columns']])
        ne.clipped(qb+x@rec['weights']).astype('<f4').tofile(out/'selected.f32')
        rec['qualifying_hashes']['selected']=ne.sha(out/'selected.f32')
        save(out/'freeze.json',rec)
        ne.audit(out,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(out,rec['qualifying_hashes'])


if __name__=='__main__':
    main()
