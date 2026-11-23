"""Check all five remote-only calibrations against direct ridge fits."""

import unittest
from unittest.mock import patch

import numpy as np

import upstream_two_remote_trajectories_ridge_v1 as ridge


class RidgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(691)
        self.known = rng.uniform(1, 5, size=(150, 51)).astype('<f4')
        self.qual = rng.uniform(1, 5, size=(71, 51)).astype('<f4')
        self.labels = rng.integers(1, 6, size=(150,)).astype('<f8')
        self.groups = np.tile(np.arange(10, dtype='i1'), 15)
        self.guard = lambda: None

    def test_five_complete_original_group_exclusions_and_qualifying_fold_bag(self):
        read = lambda lo, hi: self.known[lo:hi]
        with patch.object(ridge, 'BLOCK', 13):
            grams, rhs, weights = ridge.fit_known(read, self.labels, self.groups, 51, self.guard)
            known_batches = list(ridge.batches(read, len(self.known), weights, self.guard, known_groups=self.groups))
            qual_batches = list(ridge.batches(lambda lo, hi: self.qual[lo:hi], len(self.qual), weights, self.guard))
        self.assertEqual(grams.shape, (10, 52, 52))
        self.assertEqual(rhs.shape, (10, 52))
        self.assertEqual([lo for lo, _ in known_batches], list(range(0, 150, 13)))
        actual_known = np.concatenate([values for _, values in known_batches])
        actual_qual = np.concatenate([values for _, values in qual_batches])
        self.assertEqual(len(actual_qual), len(self.qual))
        x = np.column_stack([self.known.astype(np.float64), np.ones(len(self.known))])
        q = np.column_stack([self.qual.astype(np.float64), np.ones(len(self.qual))])
        penalty = np.diag([1000.] * 51 + [0.])
        folds = []
        expected_known = np.empty(len(self.known), dtype='<f4')
        for fold in range(5):
            train = self.groups // 2 != fold
            z = x[train]
            expected = np.linalg.solve(z.T @ z + penalty, z.T @ self.labels[train])
            np.testing.assert_allclose(weights[fold], expected, atol=2e-12, rtol=0)
            expected_known[~train] = np.clip(x[~train] @ expected, 1.05, 4.95).astype('<f4')
            folds.append(np.clip(q @ expected, 1.05, 4.95).astype('<f4'))
        np.testing.assert_array_equal(actual_known, expected_known)
        np.testing.assert_array_equal(actual_qual, np.mean(folds, axis=0, dtype=np.float64).astype('<f4'))

    def test_holdout_labels_cannot_change_that_folds_weights(self):
        read = lambda lo, hi: self.known[lo:hi]
        _, _, original = ridge.fit_known(read, self.labels, self.groups, 51, self.guard)
        labels = self.labels.copy()
        labels[self.groups // 2 == 3] = 6 - labels[self.groups // 2 == 3]
        _, _, changed = ridge.fit_known(read, labels, self.groups, 51, self.guard)
        np.testing.assert_array_equal(original[3], changed[3])
        self.assertFalse(np.array_equal(original[0], changed[0]))

    def test_comparison_uses_identical_known_populations_and_original_clipping(self):
        candidate = np.linspace(0., 6., len(self.labels), dtype='<f4')
        control = np.full(len(self.labels), 3., dtype='<f4')
        with patch.object(ridge, 'BLOCK', 13):
            scores = ridge.compare_known(candidate, control, self.labels, self.groups, self.guard)
        for model, vector in [('candidate', candidate), ('control', control)]:
            errors = (np.clip(vector.astype(np.float64), 1.05, 4.95) - self.labels) ** 2
            self.assertAlmostEqual(scores[model]['rmse'], np.sqrt(errors.mean()), places=14)
            for fold, score in enumerate(scores[model]['fold_rmse']):
                self.assertAlmostEqual(score, np.sqrt(errors[self.groups // 2 == fold].mean()), places=14)

    def test_alias_requires_complete_pair_identity(self):
        def row(name, known, qual):
            return dict(id=name, clipped_pair_sha256=dict(probex=known * 64, qual=qual * 64))

        columns = [row('epoch', 'a', 'b'), row('terminal', 'a', 'b'), row('other', 'a', 'c')]
        retained, aliases = ridge.canonical_columns(columns)
        self.assertEqual([record['id'] for record in retained], ['epoch', 'other'])
        self.assertEqual(aliases[0]['alias_of'], 'epoch')


if __name__ == '__main__':
    unittest.main()
