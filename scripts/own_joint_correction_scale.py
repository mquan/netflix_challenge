"""Fit shared scales for the three frozen, activity-dependent corrections."""
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from own_epoch23_k1_neighbors import PARENT, RESULT as NEIGHBORS
from own_epoch23_frequency_factors import RESULT as FREQUENCY
from own_epoch23_factor_regularization import RESULT as REGULARIZATION
from own_integrated_anchor import blend, freeze, joint, ne, ret, save, stable

ROOT = Path('artifacts/own-joint-correction-scale-20261127')
RESULT = Path('experiments/OWN-joint-correction-scale-20261127.json')


def load_matrix(receipts, role):
    vectors = []
    for receipt in receipts:
        if role == 'qual':
            vector = joint.read_float(receipt['qualifying_vector'], receipt['selected_sha256'])
        else:
            path = receipt['known_vector']
            assert ne.sha(path) == receipt['known_sha256']
            vector = np.load(path)
        vectors.append(vector)
    return vectors[-1], np.diff(np.column_stack(vectors).astype(float), axis=1)


def fit(x, residual):
    # Penalize changes from the incumbent scales of one.
    gram = x.T @ x + 8 * np.eye(x.shape[1])
    upper = np.linalg.cholesky(gram).T
    target = np.linalg.solve(upper.T, x.T @ residual)
    result = lsq_linear(upper, target, bounds=(-1, 1))
    assert result.success
    return result.x


def main():
    chain = [PARENT, NEIGHBORS, FREQUENCY, REGULARIZATION]
    receipts = [stable.read(path) for path in chain]
    for parent, child in zip(receipts, receipts[1:]):
        assert child['parent_sha256'] == parent['selected_sha256']
    base, x = load_matrix(receipts, 'known')
    y = ne.history('probex', 'ratings').astype(float)
    folds = ne.user_folds(ne.history('probex', 'user_idxs'))
    residual = y - base
    held = base.copy()
    for fold in range(5):
        val = folds == fold
        held[val] = ne.clipped(base[val] + x[val] @ fit(x[~val], residual[~val]))
    control = blend.metrics(base, y, folds)
    np.testing.assert_allclose(control['folds'], receipts[-1]['development']['folds'], atol=1e-12, rtol=0)
    score = blend.metrics(held, y, folds)
    weights = fit(x, residual)
    rec = dict(model=__doc__, parent_sha256=receipts[-1]['selected_sha256'],
               lineage=[dict(receipt=str(p), sha256=ne.sha(p)) for p in chain],
               control=control, development=score, scale_changes=weights.tolist(),
               accepted=bool(ret.qualifies(score, control)))
    if rec['accepted']:
        q, corrections = load_matrix(receipts, 'qual')
        # freeze() clips its scalar coefficient at 0.25.
        freeze(ROOT, rec, held, q.astype(float), 4 * (corrections @ weights),
               np.array([0.25]), design=lambda role: np.ones((len(q), 1)))
    save(RESULT, rec)
    print(rec['accepted'], score, rec.get('qualifying'))


if __name__ == '__main__':
    main()
