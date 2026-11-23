"""Test own19 production authorization and exact canonical completion requirements."""

from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import upstream_two_remote_own19_execution_v1 as owner


class Own19OwnerTests(unittest.TestCase):
    def test_missing_dispatch_cannot_open_lanes_or_study(self):
        with patch.object(owner.sys, 'stdin', SimpleNamespace(buffer=BytesIO())), \
             patch.object(owner.upstream, 'require_lanes') as lanes, \
             patch.object(owner.study, 'fit') as fit:
            with self.assertRaisesRegex(ValueError, 'Exact live owner dispatch'):
                owner.worker('known', [3, 4])
            lanes.assert_not_called()
            fit.assert_not_called()

    def proof(self):
        return dict(primary=owner.study.PRIMARY, simplex_supports_examined=524287,
                    ridge_equations=20, all_six_vectors_independently_verified=True,
                    full_inherited_source_closure_rehashed=True,
                    qualifying_labels_used_for_fitting_or_selection=False,
                    official_or_untouched_test=False, both_groups_below_target=True,
                    groups={'source0': {'rows': 1408789, 'rmse': .856},
                            'source1': {'rows': 1408342, 'rmse': .857}})

    def test_completion_verdict_requires_full_counts_and_strict_group_results(self):
        proof = self.proof()
        with patch.object(owner.study, 'require', return_value=proof):
            self.assertIs(owner.read_phase('canonical', 'fixture', lambda: None), proof)
            proof['groups']['source1']['rmse'] = .85725
            with self.assertRaisesRegex(ValueError, 'both full groups'):
                owner.read_phase('canonical', 'fixture', lambda: None)
            proof['both_groups_below_target'] = False
            self.assertIs(owner.read_phase('canonical', 'fixture', lambda: None), proof)
            proof['groups']['source1']['rows'] -= 1
            with self.assertRaisesRegex(ValueError, 'both full groups'):
                owner.read_phase('canonical', 'fixture', lambda: None)

    def test_complete_original_policy_and_audit_order(self):
        if not owner.BASELINE.is_file():
            self.skipTest('The original scientific baseline is coordinator-local evidence')
        plan = owner.declaration()
        self.assertEqual(plan['phases'], ['known', 'freeze', 'preaudit', 'audit', 'canonical'])
        self.assertTrue(plan['qualifying_labels_after_preaudit'])
        self.assertEqual(plan['local_resource_policy']['aggregate_memory_limit_bytes'], 24 * 2**30)
        self.assertEqual(plan['cpu_memory_limit'], 3 * 2**30)
        self.assertEqual(plan['original_baseline_sha256'], owner.BASELINE_SHA)


if __name__ == '__main__':
    unittest.main()
