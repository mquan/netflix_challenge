"""Run the complete nineteen-family fit and exhaustive independent replay."""

import unittest

import numpy as np

import upstream_two_remote_own19_math_v1 as calibration
import verify_upstream_two_remote_own19_math_v1 as replay


class Own19MathTests(unittest.TestCase):
    def test_every_original_simplex_support_and_twenty_ridge_equations(self):
        generator = np.random.default_rng(916)
        labels = generator.integers(1, 6, size=127).astype('<f8')
        columns = [np.clip(labels + generator.normal(0, 1.5, len(labels)), 1., 5.).astype('<f4')
                   for _ in range(calibration.FAMILIES)]
        guard = lambda: None
        weights = calibration.fit(columns, labels, guard)
        evidence = replay.verify(columns, labels, weights, guard)
        self.assertEqual(evidence['simplex_supports_examined'], 524287)
        self.assertEqual(evidence['ridge_equations'], 20)
        self.assertAlmostEqual(sum(weights['simplex_weights']), 1., 12)
        self.assertLess(evidence['simplex_objective_gap'], 1e-12)
        self.assertFalse(weights['qualifying_labels_read'])

    def test_singular_faces_do_not_discard_other_solutions_in_same_batch(self):
        systems = np.array([[[1., 1.], [1., 1.]], [[2., 0.], [0., 1.]]])
        targets = np.array([[1., 1.], [4., 3.]])
        solutions = replay.solve_faces(systems, targets)
        self.assertTrue(np.isnan(solutions[0]).all())
        np.testing.assert_array_equal(solutions[1], [2., 3.])

    def test_qualifying_placeholders_cannot_enter_the_fit(self):
        labels = np.array([0., 1.])
        columns = [np.array([1., 1.], dtype='<f4')] * calibration.FAMILIES
        with self.assertRaisesRegex(ValueError, 'Every original known rating'):
            calibration.fit(columns, labels, lambda: None)


if __name__ == '__main__':
    unittest.main()
