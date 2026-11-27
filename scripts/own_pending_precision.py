"""Measure paired development differences between the four-family fit and the Bayesian correction."""
from pathlib import Path
import numpy as np
import own_pending_ablation as ablation
from own_early_integrated import evaluate
from own_pending_ablation import joint, ne, pending, save, stable


def main():
    parent = stable.read(ablation.PARENT)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    users = ne.history('probex','user_idxs')
    folds = ne.user_folds(users)
    ratings = ne.history('probex','ratings').astype(float)
    x = pending.development_matrix(joint.inputs(),stable.read(Path('experiments/OWN-masked-family-selection-20261127.json')),
                                   stable.read(pending.contrast.OUT/'selection.json'))
    group_counts = np.bincount(users)
    groups = np.count_nonzero(group_counts)
    ref = stable.read(Path('experiments/OWN-pending-ablation-20261127.json'))
    assert ref['parent_sha256'] == parent['selected_sha256']
    full, _, metrics = evaluate(base,x,ratings,folds)
    np.testing.assert_allclose(metrics['folds'],ref['all_families']['folds'],rtol=0,atol=1e-12)
    full_loss = (full-ratings)**2
    result = {}
    for name in ['parent','bayes','without_rbm']:
        if name=='parent':
            pred = base
            expected = ref['control']
        else:
            cols = [i for i,k in enumerate(pending.NAMES) if (k=='bayes' if name=='bayes' else k!='rbm')]
            pred, _, score = evaluate(base,x[:,cols],ratings,folds)
            expected = (stable.read(Path('experiments/OWN-bayes-single-transfer-screen-20261127.json'))['arms']['mean']['score']
                        if name=='bayes' else ref['omitted_family']['rbm'])
            np.testing.assert_allclose(score['folds'],expected['folds'],rtol=0,atol=1e-12)
        loss = (pred-ratings)**2
        r = np.sqrt(loss.mean())
        assert abs(expected['pooled']-r)<1e-12
        gain = r-metrics['pooled']
        influence = (loss-loss.mean())/(2*r) - (full_loss-full_loss.mean())/(2*metrics['pooled'])
        stderr = np.linalg.norm(np.bincount(users,weights=influence))*np.sqrt(groups/(groups-1))/len(users)
        result[name] = dict(rmse_gain=gain,conditional_95_interval=[gain-1.96*stderr,gain+1.96*stderr],
                            improved_folds=sum(a<b for a,b in zip(metrics['folds'],expected['folds'])))
    save(Path('experiments/OWN-pending-precision-20261127.json'), dict(parent_sha256=parent['selected_sha256'],
         development_rows=len(users),users=int(groups),comparisons=result,full=metrics,
         interpretation='Paired user-clustered intervals conditional on the selected held-fold forecasts.'))
    print(result)


if __name__=='__main__':
    main()
