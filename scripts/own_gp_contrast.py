"""Evaluate local Gaussian process corrections relative to their exact joint-factor predictors."""
from pathlib import Path
import importlib.util
import subprocess
import numpy as np
import own_neighbor_experiment as ne
import own_original_gp as gp
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT = Path('artifacts/own-gp-contrast-20261127')
PARENT = Path('experiments/OWN-session-moments-20261127.json')


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(arms=gp.GPS,rule='Fit a single nonnegative weight capped at one on GP minus its own joint base. Noise variance one, 32 neighbors. Select the lowest pooled development RMSE improving four user folds. Recompute on combined targets and reproduce original predictions before qualifying evaluation.'))
    p = stable.read(PARENT)
    kp = Path(p['known_vector'])
    assert ne.sha(kp)==p['known_sha256']
    base = np.load(kp)
    f = ne.user_folds(ne.history('probex','user_idxs'))
    y = ne.history('probex','ratings').astype(float)
    ix = ret.map_rows()
    ctrl = blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],rtol=0,atol=1e-12)
    folder = ne.ROOT/'own-joint-cohort-source-20261126'
    manifest = stable.read(folder/'manifest.json')
    assert ne.sha(gp.ROOT_DATA)==manifest['training_data_sha256']
    arms = {}
    for name in gp.GPS:
        report = stable.read(Path('experiments',name+'.json'))
        r = stable.read(Path(report['source_manifest']))
        cmd = r['command']
        assert cmd[0]=='build/moonshot_gp' and cmd[cmd.index('--data')+1]==str(gp.ROOT_DATA)
        model = Path(cmd[cmd.index('--model')+1])
        key = {'joint128-reg005.bin':'J3-joint128-reg005','joint128-reg02.bin':'J2-joint128-reg02'}[model.name]
        source = manifest['models'][key]
        assert ne.sha(model)==r['model_artifact']['sha256']==source['model_artifact']['sha256']
        assert ne.sha(source['training_receipt'])==source['receipt_sha256']
        assert ne.sha(source['vector'])==source['vector_sha256']
        path = Path(cmd[cmd.index('--output')+1]+'.1.f32')
        assert ne.sha(path)==report['outputs'][str(path)]['sha256']
        delta = np.fromfile(path,'<f4')[ix].astype(float)-np.memmap(source['vector'],'<f4','r')[ix]
        def weight(mask):
            x=delta[mask]
            return float(np.clip(x@(y-base)[mask]/(x@x+100),0,1))
        held=base.copy()
        for k in range(5):
            val=f==k
            held[val]+=weight(~val)*delta[val]
        metrics=blend.metrics(ne.clipped(held),y,f)
        arms[name]=dict(metrics=metrics,weight=weight(slice(None)),command=cmd,
                        reference=key,original=str(path),sha256=ne.sha(path))
    eligible=[k for k in arms if ret.qualifies(arms[k]['metrics'],ctrl)]
    best=min(eligible,key=lambda k:arms[k]['metrics']['pooled']) if eligible else 'control'
    rec=dict(selected=best,arms=arms,control=ctrl,parent_sha256=p['selected_sha256'],qualifying_hashes={})
    save(OUT/'selection.json',rec)
    print(best,flush=True)
    if eligible:
        arm=arms[best]
        cmd=arm['command'].copy()
        cmd[cmd.index('--output')+1]=str(OUT/'gp')
        cmd.extend(['--append-unlabeled-queries',str(folder/'zero-queries.bin')])
        with (OUT/'training.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        source=manifest['models'][arm['reference']]
        anchor=np.memmap(source['vector'],'<f4','r')
        original=np.fromfile(arm['original'],'<f4')
        raw=np.memmap(OUT/'gp.1.f32','<f4','r')
        np.testing.assert_array_equal(raw[:len(original)],original)
        np.testing.assert_array_equal(np.memmap(OUT/'gp.base.f32','<f4','r'),anchor)
        tail=slice(len(original),None)
        delta=raw[tail].astype(float)-anchor[tail]
        path=Path(p['qualifying_vector'])
        assert ne.sha(path)==p['selected_sha256']
        ne.clipped(np.fromfile(path,'<f4').astype(float)+arm['weight']*delta).astype('<f4').tofile(OUT/'selected.f32')
        rec['qualifying_hashes']['selected']=ne.sha(OUT/'selected.f32')
    save(OUT/'freeze.json',rec)
    if eligible:
        ne.audit(OUT,ne.LABELS)
        spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(OUT,rec['qualifying_hashes'])


if __name__=='__main__':
    main()
