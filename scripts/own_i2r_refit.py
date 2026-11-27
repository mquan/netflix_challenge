"""Refit the two stages of I2R, screen the actual replay, and export frozen predictions."""
from pathlib import Path
import importlib.util
import subprocess
import numpy as np
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_resumed_factors as screen
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=screen.OUT


def main():
    selection=stable.read(OUT/'selection.json')
    assert selection['selected']=='I2R'
    selected=selection['arms']['I2R']
    binary=Path('build/netflix')
    cmds=[]
    for i,(receipt,last) in enumerate([(selected['initial'],17),(selected['continuation'],23)]):
        rec=stable.read(Path('experiments',receipt+'.json'))
        cmd=list(rec['command'])
        assert cmd[1]=='integrated'
        for path,info in rec['inputs'].items():
            if path in ('data/processed/netflix.bin','artifacts/neighbors64.bin'):
                assert ne.sha(path)==info['sha256']
        if i:cmd[cmd.index('--init-model')+1]=str(OUT/'stage-0.bin')
        cmd[cmd.index('--model')+1]=str(OUT/f'stage-{i}.bin')
        cmd[cmd.index('--predictions')+1]=str(OUT/f'stage-{i}.f32')
        cmd[cmd.index('--iterations')+1]=str(last)
        cmds.append(cmd+['--fixed-epoch'])
    save(OUT/'refit.json',dict(commands=cmds,binary_sha256=ne.sha(binary),historical_selection=selection['selected'],
         rule='Use original training rows, fixed 17 epochs then resume 18–23. Compare actual full Probe export to local historical output. Freeze a new weight on actual held-user development forecasts before exporting qualifying rows.'))
    for i,cmd in enumerate(cmds):
        with (OUT/f'stage-{i}.log').open('x') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    p=stable.read(screen.PARENT)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base=np.load(p['known_vector'])
    ix=ret.map_rows()
    actual=np.fromfile(OUT/'stage-1.f32','<f4')
    original=screen.bayes.BANK/'051.f32'
    assert ne.sha(original)==selected['source_sha256']
    gap=actual.astype(float)-np.fromfile(original,'<f4')
    src=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs'][selected['anchor']]
    assert ne.sha(src['vector'])==selected['reference_sha256']
    anchor=np.memmap(src['vector'],'<f4','r')
    d=actual[ix].astype(float)-anchor[ix]
    f=ne.user_folds(ne.history('probex','user_idxs'))
    y=ne.history('probex','ratings').astype(float)
    def fit(mask):
        v=d[mask]
        return float(np.clip(v@(y-base)[mask]/(v@v+100),0,1))
    held=base.copy()
    for k in range(5):
        val=f==k
        held[val]+=fit(~val)*d[val]
    held=ne.clipped(held)
    score=blend.metrics(held,y,f)
    ok=ret.qualifies(score,selection['control'])
    w=fit(slice(None))
    result=dict(selected='candidate' if ok else 'control',candidate=score,control=selection['control'],
                historical_replay_rms=float(np.sqrt(np.mean(gap**2))),historical_replay_max=float(np.abs(gap).max()),
                weight=w,parent_sha256=p['selected_sha256'],qualifying_hashes={})
    save(OUT/'replay-selection.json',result)
    if ok:
        output=OUT/'combined.f32'
        queries=ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin'
        cmd=[str(binary),'eval-integrated','--data','data/processed/netflix.bin','--model',str(OUT/'stage-1.bin'),
             '--graph','artifacts/neighbors64.bin','--append-unlabeled-queries',str(queries),'--predictions',str(output)]
        subprocess.run(cmd,check=True)
        raw=np.memmap(output,'<f4','r')
        n=len(actual)
        assert len(raw)==len(anchor)==n+2817131 and n==1408395
        np.testing.assert_array_equal(actual,raw[:n])
        path=Path(p['qualifying_vector'])
        assert ne.sha(path)==p['selected_sha256']
        q=np.fromfile(path,'<f4').astype(float)+w*(raw[n:].astype(float)-anchor[n:])
        ne.clipped(q).astype('<f4').tofile(OUT/'selected.f32')
        np.save(OUT/'known-selected.npy',held)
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
