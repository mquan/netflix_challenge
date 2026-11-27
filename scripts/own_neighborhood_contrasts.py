"""Screen two paired changes to our trained item-neighborhood model."""
from pathlib import Path
import numpy as np
import own_cohort_refits as joint
from own_cohort_refits import ne, ret, blend, stable, save

OUT = Path('artifacts/own-neighborhood-contrasts-20261127')
PARENT = Path('experiments/OWN-local-calibration-weights-20261127.json')
MODELS = ('N1-learned-neighborhood64', 'N2-learned-neighborhood128', 'N3-temporal-neighborhood64')


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json', dict(rule='Jointly fit N2 minus N1 and N3 minus N1 with bounded positive ridge 100 on the latest parent. Development requires lower pooled RMSE and at least four improving folds. All three models use original Netflix training ratings and no external predictions.'))
    p = stable.read(PARENT)
    assert ne.sha(p['known_vector']) == p['known_sha256']
    base = np.load(p['known_vector'])
    y = ne.history('probex','ratings').astype(float)
    f = ne.user_folds(ne.history('probex','user_idxs'))
    ix = ret.map_rows()
    sources = []
    values = []
    checked = {}
    for name, graph_name in zip(MODELS, ('G1-residual-neighbors64','G2-residual-neighbors128','G1-residual-neighbors64')):
        receipt = Path('experiments',name+'.json')
        r = stable.read(receipt)
        g = stable.read(Path('experiments',graph_name+'.json'))
        cmd = r['command']
        graph = cmd[cmd.index('--graph')+1]
        dataset = 'data/processed/netflix.bin'
        assert cmd[1] == 'neighborhood' and cmd[cmd.index('--data')+1] == dataset
        assert set(r['inputs']) == {dataset,graph,'artifacts/time-baseline.bin'}
        assert g['command'][1]=='graph' and list(g['inputs'])==[dataset]
        assert g['graph_artifact']['sha256']==r['inputs'][graph]['sha256']
        assert g['inputs'][dataset]['sha256']==r['inputs'][dataset]['sha256']
        for path, entry in r['inputs'].items():
            if path not in checked:
                checked[path] = ne.sha(path)
            assert checked[path] == entry['sha256']
        assert ne.sha(r['model_artifact']['path'])==r['model_artifact']['sha256']
        pred = r['predictions_artifact']
        values.append(joint.read_float(pred['path'],pred['sha256'])[ix].astype(float))
        sources.append(dict(name=name,receipt_sha256=ne.sha(receipt),prediction_sha256=pred['sha256']))
    x = np.column_stack([v-values[0] for v in values[1:]])
    held = base.copy()
    for k in range(5):
        val = f==k
        held[val] += x[val]@joint.fit(x[~val],(y-base)[~val])
    ctrl = blend.metrics(base,y,f)
    np.testing.assert_allclose(ctrl['folds'],p['development']['folds'],rtol=0,atol=1e-12)
    score = blend.metrics(ne.clipped(held),y,f)
    admitted = ret.qualifies(score,ctrl)
    save(OUT/'selection.json',dict(selected='candidate' if admitted else 'control', control=ctrl,
         candidate=score,weights=joint.fit(x,y-base).tolist(),sources=sources,parent_sha256=p['selected_sha256']))
    if admitted:
        np.save(OUT/'known-selected.npy',ne.clipped(held))


if __name__=='__main__':
    main()
