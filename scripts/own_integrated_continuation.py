"""Train epochs 24–32 from the verified epoch-23 checkpoint and test their incremental signal."""
from pathlib import Path
import importlib.util
import subprocess
import numpy as np
from own_integrated_activity import contexts, integrated, joint, ne, ret, save, stable, blend

OUT=Path('artifacts/own-integrated-continuation-20261127')
PARENT=Path('experiments/OWN-integrated-activity-epoch23-20261127.json')
RESULT=Path('experiments/OWN-integrated-continuation-20261127.json')


def gates(role):
    c=contexts(role,'trainx')
    return np.column_stack((np.ones(len(c)),c))


def main():
    OUT.mkdir(exist_ok=True)
    protocol=stable.read(integrated.OUT/'refit.json')
    cmd=protocol['commands'][1].copy()
    assert ne.sha(cmd[0])==protocol['binary_sha256']
    old=integrated.OUT/'stage-1.bin'
    model=OUT/'epoch32.bin'
    probe=OUT/'epoch32.f32'
    for flag,value in [('--init-model',old),('--model',model),('--predictions',probe),('--start-epoch',24),('--iterations',32)]:
        cmd[cmd.index(flag)+1]=str(value)
    parent=stable.read(PARENT)
    rule=dict(command=cmd,parent_sha256=parent['selected_sha256'],binary_sha256=protocol['binary_sha256'],
              init_sha256=ne.sha(old),neighbors_sha256=ne.sha(str(old)+'.nbr'),
              rule='Use only endpoint 32. Fit epoch32 minus epoch23 on the frozen activity-weighted parent using original-history support, ridge 100/400 and row weights clipped to [0,0.5]. Require pooled RMSE and at least four improved user folds before export.')
    save(OUT/'protocol.json',rule)
    with (OUT/'train.log').open('x') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    earlier=np.memmap(integrated.OUT/'combined.f32','<f4','r')
    later=np.fromfile(probe,'<f4')
    assert len(later)==1408395 and np.isfinite(later).all() and len(earlier)==len(later)+2817131
    np.testing.assert_array_equal(earlier[:len(later)],np.fromfile(integrated.OUT/'stage-1.f32','<f4'))
    ix=ret.map_rows()
    d=later[ix].astype(float)-earlier[ix]
    g=gates('probex')
    x=d[:,None]*g
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    base=np.load(parent['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    f=ne.user_folds(ne.history('probex','user_idxs'))
    def fit(mask):
        z=x[mask]
        return np.linalg.solve(z.T@z+np.diag([100,400,400,400]),z.T@(y-base)[mask])
    held=base.copy()
    for k in range(5):
        val=f==k
        held[val]+=d[val]*(g[val]@fit(~val)).clip(0,.5)
    held=ne.clipped(held)
    score=blend.metrics(held,y,f)
    ok=ret.qualifies(score,parent['development'])
    w=fit(slice(None))
    rec=dict(model='Epoch32 minus epoch23 integrated continuation',parent_sha256=parent['selected_sha256'],
             development=score,control=parent['development'],accepted=bool(ok),weights=w.tolist(),probe_sha256=ne.sha(probe))
    save(OUT/'selection.json',rec)
    if ok:
        combined=OUT/'combined.f32'
        subprocess.run([cmd[0],'eval-integrated','--data','data/processed/netflix.bin','--model',str(model),
                        '--graph','artifacts/neighbors64.bin','--append-unlabeled-queries',
                        str(ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin'),'--predictions',str(combined)],check=True)
        raw=np.memmap(combined,'<f4','r')
        np.testing.assert_array_equal(raw[:len(later)],later)
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256'])
        delta=raw[len(later):].astype(float)-earlier[len(later):]
        g=gates('qual')
        path=OUT/'selected.f32'
        ne.clipped(q.astype(float)+delta*(g@w).clip(0,.5)).astype('<f4').tofile(path)
        np.save(OUT/'known-selected.npy',held)
        hashes=dict(selected=ne.sha(path))
        rec.update(qualifying_hashes=hashes,selected_sha256=hashes['selected'],qualifying_vector=str(path),
                   known_vector=str(OUT/'known-selected.npy'),known_sha256=ne.sha(OUT/'known-selected.npy'))
        save(OUT/'freeze.json',rec)
        frozen=joint.read_float(path,hashes['selected'])
        for start in range(0,len(q),4096):
            sl=slice(start,start+4096)
            np.testing.assert_array_equal(frozen[sl],ne.clipped(q[sl]+delta[sl]*(g[sl]@w).clip(0,.5)).astype('<f4'))
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        verifier=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        rec.update(qualifying=verifier.verify_audit(OUT,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)
    save(RESULT,rec)


if __name__=='__main__':
    main()
