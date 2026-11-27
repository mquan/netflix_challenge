"""Test the frozen ordinal versus squared-error factor contrast on the latest ensemble."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import own_pending_joint as pending
from own_pending_joint import contrast, joint, ne, ret, blend, stable, save

OUT = Path('artifacts/own-session-transfer-20261127')
PARENT = Path('experiments/OWN-ordinal-peer-affinity-20261127.json')
RECEIPT = Path('experiments/OWN-session-transfer-20261127.json')


def screen(parent,source):
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(parent_receipt_sha256=ne.sha(PARENT),rule='Fit an incremental weight on ordinal minus squared-error 48-epoch session factors against the verified ordinal-peer ensemble. Use ridge 150 and bounds [-0.5,0.5], train on four user folds and predict the fifth. Require pooled and four improved user folds. Verify both refit vectors against the prior freeze before qualification.'))
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    base=np.load(parent['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    x=pending.session_direction(source,'probex')
    def weight(mask):
        v=x[mask]
        return float(np.clip(v@(y-base)[mask]/(v@v+150),-.5,.5))
    held=base.copy()
    for k in range(5):
        val=f==k
        held[val]+=x[val]*weight(~val)
    held=ne.clipped(held)
    ctrl=blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],parent['development']['folds'],atol=1e-12,rtol=0)
    cand=blend.metrics(held,y,f)
    ok=ret.qualifies(cand,ctrl)
    rec=dict(selected='candidate' if ok else 'control',candidate=cand,control=ctrl,
             parent_sha256=parent['selected_sha256'],source_selection_sha256=ne.sha(contrast.OUT/'selection.json'),
             weight=weight(slice(None)),qualifying_hashes={})
    if ok:
        np.save(OUT/'known-selected.npy',held)
        rec['known_sha256']=ne.sha(OUT/'known-selected.npy')
    save(OUT/'selection.json',rec)


def export(parent,source):
    rec=stable.read(OUT/'selection.json')
    assert rec['source_selection_sha256']==ne.sha(contrast.OUT/'selection.json')
    if rec['selected']=='control':
        return
    assert rec['parent_sha256']==parent['selected_sha256']
    assert ne.sha(OUT/'known-selected.npy')==rec['known_sha256']
    raw=pending.session_direction(source,'qual')
    prev=stable.read(contrast.PARENT)
    base=joint.read_float(prev['qualifying_vector'],prev['selected_sha256'])
    frozen=stable.read(contrast.OUT/'freeze.json')
    selected=joint.read_float(contrast.OUT/'selected.f32',frozen['qualifying_hashes']['selected'])
    np.testing.assert_array_equal(ne.clipped(base.astype(float)+source['weight']*raw).astype('<f4'),selected)
    q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256'])
    path=OUT/'selected.f32'
    ne.clipped(q.astype(float)+rec['weight']*raw).astype('<f4').tofile(path)
    rec['qualifying_hashes']['selected']=ne.sha(path)
    save(OUT/'freeze.json',rec)
    ne.audit(OUT,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    scores=mod.verify_audit(OUT,rec['qualifying_hashes'])['selected']
    save(RECEIPT,dict(model='Ordinal versus squared-error session factor correction',qualifying=scores,
         development=rec['candidate'],weight=rec['weight'],parent_sha256=parent['selected_sha256'],
         selected_sha256=ne.sha(path),qualifying_vector=str(path),known_vector=str(OUT/'known-selected.npy'),
         known_sha256=rec['known_sha256']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    p=stable.read(PARENT);s=stable.read(contrast.OUT/'selection.json')
    assert s['selected']=='candidate'
    (export if args.export else screen)(p,s)
