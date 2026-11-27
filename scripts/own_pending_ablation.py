"""Measure each pending family's incremental development gain with the other weights refitted."""
from pathlib import Path
import numpy as np
import own_pending_joint as pending
from own_session_transfer import PARENT
from own_pending_joint import joint, stable, ne, blend, save


def main():
    parent = stable.read(PARENT)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    x = pending.development_matrix(joint.inputs(), stable.read(Path('experiments/OWN-masked-family-selection-20261127.json')),
                                   stable.read(pending.contrast.OUT/'selection.json'))
    y = ne.history('probex', 'ratings').astype(float)
    folds = ne.user_folds(ne.history('probex', 'user_idxs'))
    results = {}
    for dropped in [None, *pending.NAMES]:
        columns = [i for i, name in enumerate(pending.NAMES) if name != dropped]
        held = base.copy()
        for k in range(5):
            val = folds == k
            w = joint.fit(x[~val][:, columns], (y-base)[~val])
            held[val] += x[val][:, columns] @ w
        results[dropped or 'all'] = blend.metrics(ne.clipped(held), y, folds)
    rec = dict(parent_sha256=parent['selected_sha256'], control=blend.metrics(base, y, folds),
               all_families=results.pop('all'), omitted_family=results)
    np.testing.assert_allclose(rec['control']['folds'], parent['development']['folds'], atol=1e-12, rtol=0)
    save(Path('experiments/OWN-pending-ablation-20261127.json'), rec)
    for name, score in results.items():
        print(name, score['pooled']-rec['all_families']['pooled'],
              sum(a>b for a,b in zip(score['folds'],rec['all_families']['folds'])))


if __name__ == '__main__':
    main()
