"""Compare five own-trained masked history predictors to existing same-family forecasts."""
from pathlib import Path
import numpy as np

import own_bayes_contrast as bayes
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT = Path("artifacts/own-masked-family-20261127")
PARENT = Path("experiments/OWN-forecast-moments-20261127.json")
ARMS = {"MT9": (70, 8), "A2": (72, 11), "A2b": (74, 10),
        "A2e": (76, 12), "A2f": (77, 10)}


def reference(name, ix):
    label = 'MT8-fixed7' if name == 'MT9' else 'A2h-snapshot-4-8'
    report = stable.read(ret.QUAL / label / 'report.json')
    path = Path(report['column'])
    assert report['state'] == 'complete' and report['training_requested']
    assert ne.sha(path) == report['column_sha256']
    assert report['dataset_manifest_sha256'] == ne.sha(ret.QUAL/'dataset/manifest.json')
    assert report['config']['objective'] == 'masked'
    return np.fromfile(path, '<f4')[ix].astype(float), label


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json', dict(arms=ARMS, parent_receipt_sha256=ne.sha(PARENT),
        design="Compare each own masked sequence predictor against the A2h epoch 4-8 snapshot average and MT9 against MT8. Fit a single weight bounded between zero and one, with a ridge penalty of 100. Select the lowest pooled RMSE that improves four user folds."))
    parent = stable.read(PARENT)
    path = Path(parent['known_vector'])
    assert ne.sha(path) == parent['known_sha256']
    base = np.load(path)
    ix = ret.map_rows()
    f = ne.user_folds(ne.history('probex', 'user_idxs'))
    y = ne.history('probex', 'ratings')
    control = blend.metrics(base, y, f)
    np.testing.assert_allclose(control['folds'], parent['development']['folds'], rtol=0, atol=1e-12)
    rank = stable.read(Path('experiments/QUAL-local79-development-rank-result-20261115.json'))
    digest = ne.sha(Path('data/processed/netflix.bin'))
    assert rank['data_sha256'] == digest
    directory = {Path(r['path']).name: r for r in rank['results']}
    results = {}
    eligible = []
    for name, (number, epoch) in ARMS.items():
        idx = directory[f'{number:03d}.f32']
        src = bayes.BANK / Path(idx['path']).name
        original = 'artifacts/masked/'+name+'-refit'
        assert idx['original_paths'] == [f'{original}.refit.e{epoch}.f32']
        assert ne.sha(src) == idx['sha256']
        receipt = stable.read(Path('experiments',name+'-refit.json'))
        cmd = receipt['command']
        assert receipt['exit_code'] == 0 and list(receipt['inputs']) == ['data/processed/netflix.bin']
        assert receipt['inputs']['data/processed/netflix.bin']['sha256'] == digest
        assert cmd[cmd.index('--data')+1] == 'data/processed/netflix.bin'
        assert cmd[cmd.index('--output')+1] == original and '--save-epochs' in cmd
        assert Path(cmd[1]).name == ('masked_history.py' if name == 'MT9' else 'masked_sequence.py')
        ref, label = reference(name, ix)
        x = np.fromfile(src,'<f4')[ix].astype(float)-ref
        residual = y-base
        def weight(mask):
            v = x[mask]
            return float(np.clip(v@residual[mask]/(v@v+100),0,1))
        held = base.copy()
        for k in range(5):
            val = f == k
            held[val] += weight(~val)*x[val]
        metrics = blend.metrics(ne.clipped(held), y, f)
        results[name] = dict(column_sha256=idx['sha256'], reference=label, epoch=epoch,
                             weight=weight(slice(None)), metrics=metrics)
        if ret.qualifies(metrics,control):
            eligible.append(name)
    selected = min(eligible,key=lambda n:results[n]['metrics']['pooled']) if eligible else 'control'
    rec = dict(selected=selected, control=control, arms=results, parent_sha256=parent['selected_sha256'])
    save(OUT/'selection.json',rec)
    print(selected,[(k,r['metrics']['pooled']) for k,r in results.items()],flush=True)


if __name__ == '__main__':
    main()
