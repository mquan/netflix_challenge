"""Verify TX300 uses the full original archive and separate supervision namespace."""

from unittest.mock import patch
import unittest

import upstream_remote_weekend_rbm800_recovery_owner_v1 as rbm
import upstream_remote_weekend_tx300_recovery_owner_v1 as tx


class TXRecoveryTests(unittest.TestCase):
    def test_engine_configuration_cannot_modify_the_live_rbm_namespace(self):
        instance = tx.engine_for_tx()
        self.assertIsNot(instance, rbm)
        self.assertEqual(instance.recovery.JOB, 's3-tx300r')
        self.assertEqual(rbm.recovery.JOB, 's3-rbm800p')
        self.assertNotEqual(instance.QUEUE, rbm.QUEUE)
        self.assertNotEqual(instance.BASELINE, rbm.BASELINE)
        self.assertEqual(instance.PROGRAM, tx.PROGRAM)
        self.assertEqual(instance.LANE, rbm.LANE)

    @unittest.skipUnless(all(path.is_file() for path in tx.recovery.TERMINAL_RECEIPTS),
                         'Original TX300 terminal evidence is coordinator-local')
    def test_exact_terminal_baseline_and_both_parts_with_all_pairs(self):
        context, spec, index, bindings = tx.recovery.prepare_context()
        self.assertEqual(len(spec['published_columns']), 25)
        self.assertEqual(len(index['parts']), 2)
        self.assertIs(context.transport.Download, tx.recovery.http1.HTTP1Download)
        plan = tx.engine_for_tx().declaration()
        baseline = tx.recovery.OLD_QUEUE / 'first-scientific-baseline.json'
        self.assertEqual(plan['baseline_sha256'], tx.recovery.TERMINAL_RECEIPTS[baseline])
        self.assertEqual(plan['source_sha256'][str(tx.ENGINE.relative_to(tx.ROOT))], tx.ENGINE_SHA)
        self.assertEqual(bindings[str(baseline.relative_to(tx.ROOT))], plan['baseline_sha256'])

    def test_changed_engine_is_rejected_before_import(self):
        with patch.object(tx.runtime.ops, 'sha', return_value='0' * 64), \
             patch.object(tx, 'isolated_module') as load:
            with self.assertRaisesRegex(ValueError, 'mechanics changed'):
                tx.engine_for_tx()
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
