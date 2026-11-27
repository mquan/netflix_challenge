"""Modulate the strength of the epoch-17 correction by rating support."""
from pathlib import Path
import importlib.util
import numpy as np
import own_epoch17_export as previous
import own_gp_support as gp_support
from own_bayes_activity import contexts
from own_integrated_snapshot import integrated, inputs, joint, ne, ret, save, stable
from own_early_integrated import blend

ROOT = Path('artifacts/own-integrated-activity-20261127')
RESULT = Path('experiments/OWN-integrated-activity-20261127.json')


def main(score_level=False, epoch23=None, neighbors=False):
    root = Path("artifacts/own-integrated-level-20261127") if score_level else ROOT
    result = Path("experiments/OWN-integrated-level-20261127.json") if score_level else RESULT
    if neighbors:
        root=Path('artifacts/own-integrated-neighbor-support-20261127')
        result=Path('experiments/OWN-integrated-neighbor-support-20261127.json')
    incumbent=stable.read(previous.RECEIPT)
    control = stable.read(RESULT) if score_level or epoch23 or neighbors else incumbent
    parent,_,arm,base,anchor,older,later,y,folds=inputs()
    if epoch23:
        root=Path('artifacts/own-integrated-activity-epoch23-20261127')
        result=Path('experiments/OWN-integrated-activity-epoch23-20261127.json')
        screen=result.with_name('OWN-integrated-activity-epoch23-screen-20261127.json')
        older=later
        if epoch23=='replay':
            assert stable.read(screen)['accepted']
            actual=np.fromfile(integrated.OUT/'stage-1.f32','<f4')
            older=actual[ret.map_rows()].astype(float)
    assert incumbent['parent_sha256']==parent['selected_sha256']
    # The integrated model uses the original rating history for both query roles.
    def design(role,forecast):
        c=contexts(role,'trainx')
        columns = [np.ones(len(c)),c]
        if score_level:
            centered = forecast-3.5
            columns.extend([centered,centered**2])
        if neighbors:
            hashes=stable.read(gp_support.OUT/'selection.json')['signals']
            rows=ret.map_rows() if role=='probex' else slice(1408395,None)
            def signal(name):
                path=gp_support.gp.OUT/f'gp.{name}.f32'
                return joint.read_float(path,hashes[name])[rows].astype(float)
            columns.extend([np.tanh(np.log1p(signal('support'))-1),
                            (4*signal('strongest')-1).clip(-1,2),
                            ((signal('effective-neighbors')-20)/12).clip(-2,1)])
        return np.column_stack(columns)
    d=older-anchor
    g=design('probex',base)
    x=d[:,None]*g
    def fit(mask):
        z=x[mask]
        return np.linalg.solve(z.T@z+np.diag([100]+[400]*(x.shape[1]-1)),z.T@(y-base)[mask])
    held=base.copy()
    for k in range(5):
        mask=folds==k
        held[mask]+=d[mask]*(g[mask]@fit(~mask)).clip(0,1)
    held=ne.clipped(held)
    score=blend.metrics(held,y,folds)
    ok=ret.qualifies(score,control['development'])
    w=fit(slice(None))
    name='Epoch-17 integrated correction weighted by user and movie rating counts'
    if epoch23:
        name=name.replace('Epoch-17','Epoch-23')
    if score_level:
        name+=' and forecast level'
    if neighbors:
        name+=" and observed neighbor support"
    rec=dict(model=name,
             parent_sha256=parent['selected_sha256'],incumbent_sha256=control['selected_sha256'],
             control=control['development'],development=score,weights=w.tolist(),accepted=bool(ok))
    if epoch23=='screen':
        rec['historical_sha256']=arm['source_sha256']
        save(screen,rec)
        print(score,ok)
        return
    if ok:
        root.mkdir(exist_ok=True)
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        ref=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs'][arm['anchor']]
        anchor=joint.read_float(ref['vector'],arm['reference_sha256'])[1408395:]
        if epoch23:
            replay=stable.read(integrated.OUT/'freeze.json')
            assert replay['selected']=='candidate'
            combined=np.memmap(integrated.OUT/'combined.f32','<f4','r')
            np.testing.assert_array_equal(combined[:1408395],actual)
            raw=combined[1408395:]
            original=stable.read(integrated.PARENT)
            check_base=joint.read_float(original['qualifying_vector'],original['selected_sha256']).astype(float)
            check_selected=joint.read_float(integrated.OUT/'selected.f32',replay['qualifying_hashes']['selected'])
            check_weight=replay['weight']
        else:
            raw=joint.read_float(previous.ROOT/'combined.f32',incumbent['combined_sha256'])[1408395:]
            check_base=q
            check_selected=joint.read_float(incumbent['qualifying_vector'],incumbent['selected_sha256'])
            check_weight=incumbent['weight']
        delta=raw.astype(float)-anchor
        np.testing.assert_array_equal(ne.clipped(check_base+check_weight*delta).astype('<f4'),check_selected)
        g=design('qual',q)
        path=root/'selected.f32'
        ne.clipped(q+delta*(g@w).clip(0,1)).astype('<f4').tofile(path)
        np.save(root/'known-selected.npy',held)
        hashes=dict(selected=ne.sha(path))
        rec.update(selected_sha256=hashes['selected'],qualifying_hashes=hashes,qualifying_vector=str(path),
                   known_vector=str(root/'known-selected.npy'),known_sha256=ne.sha(root/'known-selected.npy'))
        save(root/'freeze.json',rec)
        frozen=joint.read_float(path,hashes['selected'])
        for i in range(0,len(q),4096):
            sl=slice(i,i+4096)
            np.testing.assert_array_equal(frozen[sl],ne.clipped(q[sl]+delta[sl]*(g[sl]@w).clip(0,1)).astype('<f4'))
        ne.audit(root,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rec.update(qualifying=mod.verify_audit(root,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)
    save(result,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--epoch23',choices=['screen','replay'])
    modes.add_argument('--neighbors',action='store_true')
    modes.add_argument('--score-level',action='store_true')
    args=parser.parse_args()
    main(args.score_level,args.epoch23,args.neighbors)
