"""Check two-trajectory admission without touching numerical outputs."""

import unittest
from unittest.mock import patch

import upstream_two_remote_trajectories_sources_v1 as sources


class PairAdmissionTests(unittest.TestCase):
    def fixture(self, job):
        _, _, root = sources.runtime.paths(job)
        columns = [job + f'_ep{i:02d}' for i in range(sources.COUNTS[job] - 1)] + [job]
        hashes = {
            str((root / 'native/preds_3' / (column + suffix)).relative_to(sources.ROOT)): 'c' * 64
            for column in columns for suffix in ('.probe_3.npy', '.qual.npy')
        }
        hashes.update({str((root / (column + '.npz')).relative_to(sources.ROOT)): 'd' * 64
                       for column in columns})
        proof = dict(state=sources.PROOF_STATE, job=job, remote_commit=sources.TX_REVISION,
                     all_pairs=columns[:], rows=dict(sources.ROWS), qualifying_labels_read=False,
                     numerical_public_features_read=False, score_claimed=False,
                     full_native_training_and_factor_payloads_stream_verified=True,
                     clipped_pair_sha256={column: dict(probex='a' * 64, qual='b' * 64) for column in columns},
                     source_sha256=hashes)
        return proof, dict(name=job, published_columns=columns), root

    def test_preserves_every_expected_pair_in_declared_order(self):
        for job, count in sources.COUNTS.items():
            with self.subTest(job=job):
                proof, spec, root = self.fixture(job)
                rows = sources.pairs(proof, spec, sources.TX_REVISION, root)
                self.assertEqual(len(rows), count)
                self.assertEqual([row['id'] for row in rows],
                                 ['weekend:' + column for column in spec['published_columns']])
                self.assertTrue(all(row['known_row_map'] == sources.ROW_MAP for row in rows))
                self.assertEqual(rows[-1]['clipped_pair_sha256'], dict(probex='a' * 64, qual='b' * 64))

    def test_rejects_self_consistent_but_incomplete_trajectory(self):
        proof, spec, root = self.fixture(sources.TX_JOB)
        omitted = spec['published_columns'].pop()
        proof['all_pairs'].pop()
        del proof['clipped_pair_sha256'][omitted]
        with self.assertRaisesRegex(ValueError, 'all ordered pairs'):
            sources.pairs(proof, spec, sources.TX_REVISION, root)

    def test_rejects_outcomes_and_missing_query_hashes(self):
        for mutation in ('qualifying_labels_read', 'source_sha256'):
            with self.subTest(mutation=mutation):
                proof, spec, root = self.fixture(sources.TX_JOB)
                proof[mutation] = True if mutation == 'qualifying_labels_read' else {}
                with self.assertRaises(ValueError):
                    sources.pairs(proof, spec, sources.TX_REVISION, root)

    def test_rejects_a_live_admitted_worker(self):
        capture = dict(pid=41, pgid=41, command='original', started='fixture')
        with patch.object(sources.runtime.identity, 'process', return_value=capture):
            with self.assertRaisesRegex(ValueError, 'must be terminal'):
                sources.require_terminal([capture])


if __name__ == '__main__':
    unittest.main()
