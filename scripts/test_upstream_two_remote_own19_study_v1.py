"""Run all five own19 scientific stages on matched synthetic populations."""

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import upstream_two_remote_own19_study_v1 as study


class Own19StudyTests(unittest.TestCase):
    def test_only_complete_independent_preaudit_opens_both_recovered_groups(self):
        rng = np.random.default_rng(1203)
        counts = dict(known=83, qualifying=71)
        guard = lambda extra_disk_bytes=0: None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            bindings = {}
            labels = rng.integers(1, 6, size=counts['known']).astype('<f8')
            np.save(root / 'labels.npy', labels, allow_pickle=False)
            bindings['labels.npy'] = hashlib.sha256((root / 'labels.npy').read_bytes()).hexdigest()
            rows = []
            family_ids = study.sources.BASE_IDS + [study.sources.FAMILY_ID]
            for number, identity in enumerate(family_ids):
                row = dict(id=identity)
                for query, count in counts.items():
                    relative = f'{number}-{query}.f32'
                    rng.uniform(1., 5., size=count).astype('<f4').tofile(root / relative)
                    bindings[relative] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
                    row[query + '_prediction'] = relative
                rows.append(row)
            records = study.io.inputs.verify_files(root, bindings, guard)
            recovered = np.column_stack([rng.integers(1, 6, size=71), np.r_[np.zeros(36), np.ones(35)]])
            local = dict(ROOT=root, REPORT=root / 'report', ART=root / 'artifacts', COUNTS=counts,
                         KNOWN_LABELS=root / 'labels.npy')
            with patch.multiple(study, **local), \
                 patch.object(study.io, 'ROOT', root), \
                 patch.object(study.sources.previous, 'ROOT', root), \
                 patch.object(study.sources.previous, 'COUNTS', counts), \
                 patch.object(study.sources.previous_replay, 'GROUP_COUNTS', {0: 36, 1: 35}), \
                 patch.object(study.sources.previous_replay, 'labels', return_value=(recovered, 'synthetic')) as read_labels, \
                 patch.object(study, 'source_data', return_value=(rows, bindings, {}, records)):
                phase = {'known': study.fit(guard)['sha256']}
                phase['freeze'] = study.freeze(phase['known'], guard)['sha256']
                self.assertEqual(read_labels.call_count, 0)
                unverified = dict(phase, preaudit='a' * 64)
                with self.assertRaises(FileNotFoundError):
                    study.audit(unverified, guard)
                read_labels.assert_not_called()
                phase['preaudit'] = study.preaudit(phase, guard)['sha256']
                unverified = dict(phase, preaudit='a' * 64)
                with self.assertRaisesRegex(ValueError, 'expected hash mismatch'):
                    study.audit(unverified, guard)
                read_labels.assert_not_called()
                phase['audit'] = study.audit(phase, guard)['sha256']
                proof = study.canonical(phase, guard)
                self.assertEqual(read_labels.call_count, 2)
                result = study.sources.runtime.read(Path(proof['path']))
                self.assertEqual(result['primary'], study.PRIMARY)
                self.assertEqual(result['simplex_supports_examined'], 524287)
                self.assertEqual(result['ridge_equations'], 20)
                self.assertEqual([group['rows'] for group in result['groups'].values()], [36, 35])
                self.assertFalse(result['qualifying_labels_used_for_fitting_or_selection'])
                self.assertEqual(result['predecessor_sha256'], phase)

    def test_strict_primary_threshold_requires_both_groups(self):
        source = dict(source0=dict(rows=2, rmse=.85725), source1=dict(rows=2, rmse=.8))
        frozen = {'outputs': {study.PRIMARY: {'sha256': 'fixture'}}}
        with patch.object(study.sources.previous_replay, 'score_groups', return_value=source):
            verdict = study.score(study.PRIMARY, np.array([3.], dtype='<f4'), None, frozen, lambda: None)
            self.assertFalse(verdict['both_groups_below_target'])
        scores = deepcopy(source)
        scores['source0']['rmse'] = .857249
        with patch.object(study.sources.previous_replay, 'score_groups', return_value=scores):
            verdict = study.score(study.PRIMARY, np.array([3.], dtype='<f4'), None, frozen, lambda: None)
            self.assertTrue(verdict['both_groups_below_target'])


if __name__ == '__main__':
    unittest.main()
