"""Prove that the recovered own19 owner selects only the separate verified pair."""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import upstream_two_remote_own19_execution_v1 as original
import upstream_two_remote_recovered_own19_execution_v1 as recovered


class RecoveredOwn19Tests(unittest.TestCase):
    def test_frozen_primary_and_science_are_preserved_in_the_new_namespace(self):
        owner = recovered.engine()
        self.assertIsNot(owner, original)
        self.assertIsNot(owner.study, original.study)
        self.assertIsNot(owner.provider, original.provider)
        self.assertNotEqual(owner.REPORT, original.REPORT)
        self.assertNotEqual(owner.study.REPORT, original.study.REPORT)
        self.assertNotEqual(owner.provider.remote_owner.REPORT, original.provider.remote_owner.REPORT)
        self.assertEqual(owner.study.CANDIDATES, original.study.CANDIDATES)
        self.assertEqual(owner.study.TARGET, .85725)
        self.assertEqual(owner.PHASES, original.PHASES)
        self.assertEqual(owner.LANES, original.LANES)
        self.assertEqual(owner.BASELINE, original.BASELINE)

    def test_prerequisite_requires_recovered_owner_release(self):
        owner = recovered.engine()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            older = root / 'own18'
            own = root / 'recovered'
            older.mkdir()
            own.mkdir()

            def write(parent, name, value):
                (parent / name).write_text(json.dumps(value), encoding='utf-8')

            write(older, 'completion.json', dict(state=owner.provider.previous_owner.COMPLETE,
                                                qualifying_labels_used_for_fitting_or_selection=False,
                                                both_groups_below_target=False))
            write(older, 'owner-release.json', dict(state='all_original_own18_workers_terminal_after_canonical_audit'))
            write(own, 'completion.json', dict(state=owner.upstream.COMPLETE, qualifying_labels_read=False))
            with patch.object(owner.provider.previous_owner, 'REPORT', older), \
                 patch.object(owner.upstream, 'REPORT', own), \
                 patch.object(owner.upstream, 'bind', return_value={'fixture': 'digest'}):
                with self.assertRaises(FileNotFoundError):
                    owner.prerequisites()
                write(own, 'owner-release.json', dict(state='all_remote_ridge_workers_terminal_after_independent_pair_replay'))
                self.assertEqual(owner.prerequisites(), (True, {'fixture': 'digest'}))


if __name__ == '__main__':
    unittest.main()
