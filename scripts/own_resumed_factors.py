"""Screen two documented own-trained factor models against matching rank baselines."""
from pathlib import Path
import numpy as np
import own_bayes_contrast as bayes
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT=Path('artifacts/own-resumed-factors-20261127')
PARENT=Path('experiments/OWN-neighbor-moments-20261127.json')
ARMS={'I2R':('051','I2-integrated-f64-koren','I2R-integrated-f64-resume','J1-joint64'),
      'T6R':('052','T6-f256-lr012-reg015-d93','T6R-f256-resume','K1-joint256-reg02-d97-mt')}


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json',dict(rule='Compare the resumed rank-64 integrated neighbor-factor model against J1 and the resumed rank-256 factor model against K1. Fit bounded positive ridge weights (penalty 100) and select the best arm improving pooled error and four held-user folds. For an admitted arm, reproduce its two local training stages and check actual refit development predictions before qualification.'))
    p=stable.read(PARENT)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    base=np.load(p['known_vector'])
    ix=ret.map_rows()
    f=ne.user_folds(ne.history('probex','user_idxs'))
    y=ne.history('probex','ratings').astype(float)
    ctrl=blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],rtol=0,atol=1e-12)
    sources={**stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')['models'],
             **stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs']}
    ds=Path('data/processed/netflix.bin');data_hash=ne.sha(ds)
    graph=stable.read(Path('experiments/G1-residual-neighbors64.json'))
    graph_file=Path(graph['graph_artifact']['path'])
    assert graph['command'][1:]==['graph','--data',str(ds),'--graph',str(graph_file),'--neighbors','64','--history-cap','256']
    assert ne.sha(graph_file)==graph['graph_artifact']['sha256'] and graph['inputs'][str(ds)]['sha256']==data_hash
    rows={}
    for name,(num,initial,continued,ref) in ARMS.items():
        first,last=[stable.read(Path('experiments',k+'.json')) for k in (initial,continued)]
        c1,c2=[r['command'] for r in (first,last)]
        assert c2[1]==c1[1] and c1[1] in ('joint','integrated') and '--init-model' not in c1
        assert c2[c2.index('--init-model')+1]==c1[c1.index('--model')+1]
        for r in (first,last):
            assert r['inputs'][str(ds)]['sha256']==data_hash
            if name=='I2R':
                assert r['inputs'][str(graph_file)]['sha256']==graph['graph_artifact']['sha256']
        raw=bayes.BANK/(num+'.f32')
        assert last['exit_code']==0 and ne.sha(raw)==last['predictions_artifact']['sha256']
        anchor=sources[ref]
        assert ne.sha(anchor['vector'])==anchor['vector_sha256']
        d=np.fromfile(raw,'<f4')[ix].astype(float)-np.memmap(anchor['vector'],'<f4','r')[ix]
        def fit(mask):
            v=d[mask]
            return float(np.clip(v@(y-base)[mask]/(v@v+100),0,1))
        held=base.copy()
        for k in range(5):
            val=f==k
            held[val]+=fit(~val)*d[val]
        rows[name]=dict(candidate=blend.metrics(ne.clipped(held),y,f),weight=fit(slice(None)),source_sha256=ne.sha(raw),
                        anchor=ref,reference_sha256=anchor['vector_sha256'],initial=initial,continuation=continued)
    eligible=[k for k in rows if ret.qualifies(rows[k]['candidate'],ctrl)]
    best=min(eligible,key=lambda k:rows[k]['candidate']['pooled']) if eligible else 'control'
    save(OUT/'selection.json',dict(selected=best,arms=rows,control=ctrl,parent_sha256=p['selected_sha256']))
    print(best,rows,flush=True)


if __name__=='__main__':
    main()
