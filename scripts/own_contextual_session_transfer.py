"""Gate the ordinal session-factor correction by forecast level and history support."""
from pathlib import Path
import argparse
import importlib.util
import numpy as np
import own_session_transfer as fixed
from own_session_transfer import joint, ne, ret, blend, stable, save

OUT = Path('artifacts/own-contextual-session-transfer-20261127')
RECEIPT = Path('experiments/OWN-contextual-session-transfer-20261127.json')


def design(role,base):
    split='trainx' if role=='probex' else 'fulltrain'
    u=ne.history(role,'user_idxs')
    i=ne.history(role,'item_idxs')
    activity=np.tanh((np.log1p(ne.history(split,'user_cnts')[u])-5)/1.5)
    popularity=np.tanh((np.log1p(ne.history(split,'item_cnts')[i])-8)/2)
    z=(base-3.5).clip(-2,1.5)
    return np.column_stack((np.ones(len(base)),z,z*z,activity,popularity))


def screen(p,old):
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(rule='Estimate the ordinal-minus-squared session weight using a ridge-150 intercept and ridge-600 score, score-squared, activity and popularity terms. Cap each row’s fitted weight at +/-0.5. Require pooled and four better user folds against both the original parent and the constant-weight session correction before export.'))
    src=stable.read(fixed.contrast.OUT/'selection.json')
    delta=fixed.pending.session_direction(src,'probex')
    assert ne.sha(p['known_vector'])==p['known_sha256']
    b=np.load(p['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    gates=design('probex',b)
    x=gates*delta[:,None]
    def fit(mask):
        z=x[mask]
        return np.linalg.solve(z.T@z+np.diag([150,600,600,600,600]),z.T@(y-b)[mask])
    pred=b.copy()
    for k in range(5):
        sel=f==k
        pred[sel]+=delta[sel]*(gates[sel]@fit(~sel)).clip(-.5,.5)
    pred=ne.clipped(pred)
    ctrl=blend.metrics(b,y,f)
    np.testing.assert_allclose(ctrl['folds'],old['control']['folds'],rtol=0,atol=1e-12)
    assert old['parent_sha256']==p['selected_sha256'] and old['selected']=='candidate'
    score=blend.metrics(pred,y,f)
    ok=all(ret.qualifies(score,r) for r in (ctrl,old['candidate']))
    result=dict(selected='candidate' if ok else 'control',candidate=score,control=old['candidate'],
                parent_sha256=p['selected_sha256'],weights=fit(slice(None)).tolist(),qualifying_hashes={})
    if ok:
        np.save(OUT/'known-selected.npy',pred)
        result['known_sha256']=ne.sha(OUT/'known-selected.npy')
    save(OUT/'selection.json',result)


def export(p,old):
    s=stable.read(OUT/'selection.json')
    if s['selected']=='control':
        return
    raw=fixed.pending.session_direction(stable.read(fixed.contrast.OUT/'selection.json'),'qual')
    b=joint.read_float(p['qualifying_vector'],s['parent_sha256']).astype(float)
    frozen=stable.read(fixed.OUT/'freeze.json')
    assert frozen['weight']==old['weight'] and frozen['parent_sha256']==s['parent_sha256']
    ref=joint.read_float(fixed.OUT/'selected.f32',frozen['qualifying_hashes']['selected'])
    np.testing.assert_array_equal(ne.clipped(b+old['weight']*raw).astype('<f4'),ref)
    gate=design('qual',b)
    w=(gate@s['weights']).clip(-.5,.5)
    path=OUT/'selected.f32'
    ne.clipped(b+w*raw).astype('<f4').tofile(path)
    s['qualifying_hashes']['selected']=ne.sha(path)
    save(OUT/'freeze.json',s)
    ne.audit(OUT,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    score=mod.verify_audit(OUT,s['qualifying_hashes'])['selected']
    save(RECEIPT,dict(model='Contextual ordinal session factor correction',qualifying=score,
         development=s['candidate'],weights=s['weights'],parent_sha256=s['parent_sha256'],
         selected_sha256=ne.sha(path),qualifying_vector=str(path),known_vector=str(OUT/'known-selected.npy'),
         known_sha256=s['known_sha256']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    (export if args.export else screen)(stable.read(fixed.PARENT),stable.read(fixed.OUT/'selection.json'))
