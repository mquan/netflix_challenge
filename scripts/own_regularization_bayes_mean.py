"""Export the preselected equal-average Bayesian contrast on the regularization ensemble."""
from pathlib import Path

import numpy as np

import own_bayes_average as average
import own_bayes_single_transfer as single
from own_epoch23_factor_regularization import RESULT as PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, stable

SCREEN = Path('experiments/own-regularization-bayes-screen.json')
ROOT = Path('artifacts/own-regularization-bayes-mean-20261127')


def main():
    parent, _, base, directions, y, folds, control = single.development_inputs(PARENT)
    frozen = stable.read(SCREEN)
    assert parent['selected_sha256'] == frozen['parent_sha256'] and control == frozen['control']
    arm = frozen['arms']['mean']
    assert arm['admitted']
    x = np.column_stack(list(directions.values())).mean(axis=1, keepdims=True)
    w = joint.fit(x, y - base)
    np.testing.assert_array_equal(w, arm['weights'])
    held = base.copy()
    for k in range(5):
        val = folds == k
        held[val] += x[val] @ joint.fit(x[~val], (y-base)[~val])
    held = ne.clipped(held)
    assert single.blend.metrics(held, y, folds) == arm['score']
    q = joint.read_float(parent['qualifying_vector'], parent['selected_sha256']).astype(float)
    anchor_hash = stable.read(single.bayes.blend.OUT/'ablation-06/freeze.json')['qual_sources']['bayes']['sha256']
    anchor = joint.read_float(ret.OUT/'bayes/model.f32', anchor_hash)
    deltas = []
    hashes = {}
    for root, seed in [(average.OUT, '7'), (single.bayes.OUT, '13')]:
        assert 'kept=144 sweep=160' in (root/'training.log').read_text().splitlines()[-1]
        refit = stable.read(root/'refit.json')
        cmd = refit['command']
        assert cmd[cmd.index('--seed')+1] == seed
        assert ne.sha(cmd[0]) == refit['binary_sha256']
        assert ne.sha(cmd[cmd.index('--data')+1]) == refit['data_sha256']
        hashes[seed] = ne.sha(root/'model.f32')
        vector = joint.read_float(root/'model.f32', hashes[seed])
        assert vector.shape == anchor.shape == q.shape
        deltas.append(vector.astype(float) - anchor)
    rec = dict(model=__doc__, parent_sha256=parent['selected_sha256'], screen_sha256=ne.sha(SCREEN),
               source_sha256=hashes, anchor_sha256=anchor_hash, weights=w.tolist(), development=arm['score'])
    freeze(ROOT, rec, held, q, np.mean(deltas, axis=0), w,
           design=lambda role: np.ones((len(q), 1)))
    save(Path('experiments/OWN-regularization-bayes-mean-20261127.json'), rec)


if __name__ == '__main__':
    main()
