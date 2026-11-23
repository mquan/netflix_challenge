"""Exercise independent compact replay and rejection of changed frozen results."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import upstream_two_remote_trajectories_ridge_v1 as ridge
from upstream_factored_rbm_inputs import verify_files
import verify_upstream_two_remote_trajectories_ridge_v1 as replay


class ReplayTests(unittest.TestCase):
    def test_full_independent_fit_and_every_frozen_bit(self):
        rng = np.random.default_rng(119)
        counts = dict(probex=150, qual=63)
        known = rng.uniform(1, 5, size=(counts['probex'], 51)).astype('<f4')
        qual = rng.uniform(1, 5, size=(counts['qual'], 51)).astype('<f4')
        labels = rng.integers(1, 6, size=len(known)).astype('<f8')
        groups = np.tile(np.arange(10, dtype='i1'), 15)
        guard = lambda: None

        def read_known(lo, hi):
            return known[lo:hi]

        def read_qual(lo, hi):
            return qual[lo:hi]

        with patch.object(ridge, 'BLOCK', 37), patch.multiple(
            replay, COUNTS=counts, REPLAY_BLOCK=19, PREDICTION_BLOCK=37
        ):
            _, _, weights = ridge.fit_known(read_known, labels, groups, 51, guard)
            evidence = replay.check_weights(known, labels, groups, weights, guard)
            self.assertEqual(evidence['equations'], 260)
            prediction = np.concatenate([block for _, block in
                ridge.batches(read_known, len(known), weights, guard, known_groups=groups)])
            frozen = np.concatenate([block for _, block in ridge.batches(read_qual, len(qual), weights, guard)])
            self.assertEqual(replay.check_predictions('probex', known, prediction, weights, guard, groups=groups), len(known))
            self.assertEqual(replay.check_predictions('qual', qual, frozen, weights, guard), len(qual))
            frozen[0] = np.nextafter(frozen[0], np.float32(np.inf))
            with self.assertRaisesRegex(ValueError, 'Every frozen prediction bit'):
                replay.check_predictions('qual', qual, frozen, weights, guard)
            weights[0, 2] += .001
            with self.assertRaisesRegex(ValueError, 'equations or coefficient replay'):
                replay.check_weights(known, labels, groups, weights, guard)

    def test_compact_descriptor_queries_and_omitted_alias_rechecked(self):
        known = np.array([3., 2., 7.], dtype='<f4')
        qual = np.array([7., 4.], dtype='<f4')
        counts = {'probex': len(known), 'qual': len(qual)}
        guard = lambda: None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = []
            bindings = {}
            for name in ('original', 'alias'):
                filename = name + '.npz'
                path = root / filename
                np.savez_compressed(path, probex=known, qual=qual)
                bindings[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
                hashes = {key: hashlib.sha256(np.clip(value, 0, 6).tobytes()).hexdigest()
                          for key, value in [('probex', known), ('qual', qual)]}
                candidates.append(dict(id=name, compact_pair=filename, clipped_pair_sha256=hashes))
            records = verify_files(root, bindings, guard)
            with patch.multiple(replay, ROOT=root, COUNTS=counts):
                for query, original in (('probex', known), ('qual', qual)):
                    matrix = replay.compact_matrix(query, candidates, candidates[:1], records, guard)
                    np.testing.assert_array_equal(matrix[:, 0], np.clip(original, 0, 6))
                candidates[1]['clipped_pair_sha256']['qual'] = 'a' * 64
                with self.assertRaisesRegex(ValueError, 'compact prediction hash changed'):
                    replay.compact_matrix('qual', candidates, candidates[:1], records, guard)


if __name__ == '__main__':
    unittest.main()
