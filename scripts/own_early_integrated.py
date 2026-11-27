"""Freeze an integrated correction alone and with session factors before the longer refits finish."""
from pathlib import Path
import argparse
import importlib.util
import numpy as np
import own_pending_three as three
import own_session_transfer as session
import own_pending_integrated as pending
from own_pending_integrated import integrated, joint, ne, ret, stable, blend, save

OUT = Path('artifacts/own-early-integrated-20261127')
PARENT = session.PARENT


def evaluate(base,x,y,fold):
    held=base.copy()
    for k in range(5):
        val=fold==k
        held[val]+=x[val]@joint.fit(x[~val],(y-base)[~val])
    held=ne.clipped(held)
    return held,joint.fit(x,y-base),blend.metrics(held,y,fold)


def main(stage,export):
    root=OUT/stage
    root.mkdir(parents=True,exist_ok=True)
    p=stable.read(PARENT)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    b=np.load(p['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    ctrl=blend.metrics(b,y,f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],atol=1e-12,rtol=0)
    ix=ret.map_rows()
    src=stable.read(integrated.OUT/'selection.json')
    assert src['selected']=='I2R'
    arm=src['arms']['I2R']
    ref=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs'][arm['anchor']]
    anchor=joint.read_float(ref['vector'],arm['reference_sha256'])
    checks=[ctrl]
    if not export:
        save(root/'protocol.json',dict(rule='Test a nonnegative bounded ridge-100 weight on the verified I2R minus J1 forecast; repeat on the actual replay before qualification. The joint fit adds ordinal minus squared session forecasts and must improve on both standalone corrections in pooled RMSE and four held-user folds. The masked-joint stage adds A2e minus A2h and also requires improvement over the two-model combination and the standalone transformer correction.',stage=stage,parent_sha256=p['selected_sha256']))
        orig=joint.read_float(integrated.bayes.BANK/'051.f32',arm['source_sha256'])
    else:
        if stable.read(root/'screen.json')['selected']=='control':
            return
        fr=stable.read(integrated.OUT/'freeze.json')
        if fr['selected']!='candidate':
            save(root/'replay-selection.json',dict(selected='control',reason='Integrated replay failed its parent gate.'))
            return
        orig=np.memmap(integrated.OUT/'combined.f32','<f4','r')
        np.testing.assert_array_equal(orig[:1408395],np.fromfile(integrated.OUT/'stage-1.f32','<f4'))
    cols=[orig[ix].astype(float)-anchor[ix]]
    if stage in ('joint','masked-joint'):
        first=stable.read(OUT/'integrated'/('replay-selection.json' if export else 'screen.json'))
        if first['selected']=='candidate':
            checks.append(first['candidate'])
        sq=stable.read(session.OUT/'selection.json')
        assert sq['selected']=='candidate' and sq['parent_sha256']==p['selected_sha256']
        checks.append(sq['candidate'])
        s=stable.read(session.contrast.OUT/'selection.json')
        cols.append(session.pending.session_direction(s,'probex'))
    if stage=='masked-joint':
        pair=stable.read(OUT/'joint'/('replay-selection.json' if export else 'screen.json'))
        if pair['selected']=='candidate':
            checks.append(pair['candidate'])
        masked_solo=stable.read(Path('artifacts/own-ordinal-masked-20261127/selection.json'))
        assert masked_solo['parent_known_sha256']==p['known_sha256'] and masked_solo['selected']=='candidate'
        checks.append(masked_solo['candidate'])
        source=stable.read(Path('experiments/OWN-masked-family-selection-20261127.json'))
        assert source['selected']=='A2e'
        ma=source['arms']['A2e']
        reference,label=three.masked.reference('A2e',ix)
        assert label==ma['reference']
        cols.append(joint.read_float(three.masked.bayes.BANK/'076.f32',ma['column_sha256'])[ix].astype(float)-reference)
    held,w,score=evaluate(b,np.column_stack(cols),y,f)
    ok=all(ret.qualifies(score,r) for r in checks)
    rec=dict(selected='candidate' if ok else 'control',candidate=score,controls=checks,
             weights=w.tolist(),parent_sha256=p['selected_sha256'],integrated_source_sha256=arm['source_sha256'])
    save(root/('replay-selection.json' if export else 'screen.json'),rec)
    if not export or not ok:
        return
    delta=orig[1408395:].astype(float)-anchor[1408395:]
    old=stable.read(integrated.PARENT)
    oldq=joint.read_float(old['qualifying_vector'],old['selected_sha256'])
    rebuilt=ne.clipped(oldq.astype(float)+fr['weight']*delta).astype('<f4')
    np.testing.assert_array_equal(rebuilt,joint.read_float(integrated.OUT/'selected.f32',fr['qualifying_hashes']['selected']))
    q=joint.read_float(p['qualifying_vector'],p['selected_sha256']).astype(float)
    pred=q+w[0]*delta
    if stage in ('joint','masked-joint'):
        ds=session.pending.session_direction(s,'qual')
        sf=stable.read(session.OUT/'freeze.json')
        np.testing.assert_array_equal(ne.clipped(q+sq['weight']*ds).astype('<f4'),
             joint.read_float(session.OUT/'selected.f32',sf['qualifying_hashes']['selected']))
        pred+=w[1]*ds
    if stage=='masked-joint':
        pred+=w[2]*three.masked_qual(source)
    path=root/'selected.f32'
    ne.clipped(pred).astype('<f4').tofile(path)
    np.save(root/'known-selected.npy',held)
    rec['qualifying_hashes']=dict(selected=ne.sha(path))
    save(root/'freeze.json',rec)
    ne.audit(root,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    audit=mod.verify_audit(root,rec['qualifying_hashes'])['selected']
    save(Path('experiments',f'OWN-early-{stage}-replay-20261127.json'),
         dict(model=stage,development=score,qualifying=audit,weights=w.tolist(),parent_sha256=p['selected_sha256'],
              selected_sha256=ne.sha(path),qualifying_vector=str(path),known_vector=str(root/'known-selected.npy'),
              known_sha256=ne.sha(root/'known-selected.npy')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['integrated','joint','masked-joint'])
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args();main(args.stage,args.export)
