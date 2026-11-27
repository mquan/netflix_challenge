"""Compare the session and masked-model transfers on the verified epoch-23 parent."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import own_pending_joint as pending
from own_early_integrated import evaluate
from own_pending_joint import blend, contrast, joint, masked, ne, ret, save, stable, previous

ROOT=Path('artifacts/own-epoch23-session-masked-20261127')
PARENT=Path('experiments/OWN-integrated-activity-epoch23-20261127.json')
SCREEN=Path('experiments/OWN-epoch23-session-masked-screen-20261127.json')
MASK=Path('experiments/OWN-masked-family-selection-20261127.json')
STAGES={'session':[0],'masked':[1],'combined':[0,1]}


def screen():
    p=stable.read(PARENT)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base=np.load(p['known_vector'])
    ss=stable.read(contrast.OUT/'selection.json')
    ms=stable.read(MASK)
    assert ss['selected']=='candidate' and ms['selected']=='A2e'
    ix=ret.map_rows()
    arm=ms['arms']['A2e']
    anchor,label=masked.reference('A2e',ix)
    assert arm['reference']==label
    md=joint.read_float(masked.bayes.BANK/'076.f32',arm['column_sha256'])[ix].astype(float)-anchor
    x=np.column_stack((pending.session_direction(ss,'probex'),md))
    y=ne.history('probex','ratings').astype(float)
    fold=ne.user_folds(ne.history('probex','user_idxs'))
    ctrl=blend.metrics(base,y,fold)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],rtol=0,atol=1e-12)
    results={}
    for name,cols in STAGES.items():
        held,w,score=evaluate(base,x[:,cols],y,fold)
        controls=[ctrl]
        if name=='combined':
            controls.extend(r['development'] for r in results.values())
        ok=all(ret.qualifies(score,ref) for ref in controls)
        r=dict(accepted=bool(ok),development=score,weights=w.tolist())
        if ok:
            root=ROOT/name
            root.mkdir(parents=True,exist_ok=True)
            np.save(root/'known-selected.npy',held)
            r.update(known_vector=str(root/'known-selected.npy'),known_sha256=ne.sha(root/'known-selected.npy'))
        results[name]=r
    save(SCREEN,dict(parent_sha256=p['selected_sha256'],control=ctrl,arms=results,
                     masked_selection_sha256=ne.sha(MASK),session_selection_sha256=ne.sha(contrast.OUT/'selection.json')))
    print([(k,v['accepted'],v['development']['pooled']) for k,v in results.items()])


def export(name):
    s=stable.read(SCREEN);p=stable.read(PARENT)
    assert p['selected_sha256']==s['parent_sha256']
    rec=s['arms'][name]
    if not rec['accepted']:
        return
    assert ne.sha(rec['known_vector'])==rec['known_sha256']
    x=[]
    if 0 in STAGES[name]:
        assert ne.sha(contrast.OUT/'selection.json')==s['session_selection_sha256']
        ss=stable.read(contrast.OUT/'selection.json')
        d=pending.session_direction(ss,'qual')
        prior=stable.read(contrast.PARENT)
        b=joint.read_float(prior['qualifying_vector'],prior['selected_sha256'])
        np.testing.assert_array_equal(ne.clipped(b.astype(float)+ss['weight']*d).astype('<f4'),joint.await_freeze(contrast.OUT))
        x.append(d)
    if 1 in STAGES[name]:
        assert ne.sha(MASK)==s['masked_selection_sha256']
        x.append(previous.masked_qual(stable.read(MASK)))
    root=ROOT/name
    q=joint.read_float(p['qualifying_vector'],p['selected_sha256'])
    w=np.array(rec['weights'])
    pred=q.astype(float)+sum(v*d for v,d in zip(w,x,strict=True))
    path=root/'selected.f32'
    ne.clipped(pred).astype('<f4').tofile(path)
    hashes=dict(selected=ne.sha(path))
    rec.update(model=name,parent_sha256=p['selected_sha256'],qualifying_hashes=hashes,qualifying_vector=str(path),
               selected_sha256=hashes['selected'])
    save(root/'freeze.json',rec)
    frozen=joint.read_float(path,hashes['selected'])
    for start in range(0,len(q),4096):
        sl=slice(start,start+4096)
        rhs=sum(d[sl]*v for d,v in zip(x,w,strict=True))
        np.testing.assert_array_equal(frozen[sl],ne.clipped(q[sl]+rhs).astype('<f4'))
    ne.audit(root,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    rec.update(qualifying=verifier.verify_audit(root,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)
    save(Path('experiments')/f'OWN-epoch23-{name}-transfer-20261127.json',rec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',choices=STAGES)
    a=parser.parse_args()
    export(a.export) if a.export else screen()
