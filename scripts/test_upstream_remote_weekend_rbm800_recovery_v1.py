"""Exercise RBM800 recovery gate and original resource limits without training."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import upstream_remote_weekend_return as frozen
import upstream_remote_weekend_rbm800_recovery_owner_v1 as owner
import upstream_remote_weekend_rbm800_recovery_v1 as recovery


class RecoveryTests(unittest.TestCase):
    @unittest.skipUnless(all(path.is_file() for path in recovery.TERMINAL_RECEIPTS),
                         'Original RBM800 terminal evidence is local to the coordinator')
    def test_uses_complete_pinned_commit_and_frozen_validator(self):
        context, spec, index, bindings = recovery.prepare_context()
        self.assertIs(context.verifier.transport, context.transport)
        self.assertIs(context.transport.Download, recovery.http1.HTTP1Download)
        self.assertIsNot(frozen.Download, context.transport.Download)
        self.assertEqual(len(spec['published_columns']), 26)
        self.assertEqual(len(index['parts']), 3)
        self.assertEqual(bindings[str(owner.BASELINE.relative_to(owner.runtime.ROOT))],
                         recovery.TERMINAL_RECEIPTS[owner.BASELINE])

    def test_rejects_recovery_while_old_worker_is_live(self):
        worker = dict(pid=3, pgid=3, started='fixture', command='worker')
        captures = [{'pid': 1}, {'watchdog': {'pid': 2}}, worker]
        with patch.object(owner.runtime, 'check_bindings'), \
             patch.object(owner.runtime, 'read', side_effect=captures), \
             patch.object(owner.runtime.identity, 'process', side_effect=[None, None, worker]):
            with self.assertRaisesRegex(ValueError, 'still has a live'):
                recovery.require_terminal_attempt()

    def test_rejects_worker_without_parent_gate_before_archive_or_headroom(self):
        read_fd, write_fd = owner.os.pipe()
        owner.os.close(write_fd)
        with patch.object(recovery, 'prepare_context') as prepare:
            with self.assertRaisesRegex(RuntimeError, 'launch authorization'):
                owner.worker('transport', -1, read_fd)
            prepare.assert_not_called()

    def test_three_consecutive_samples_after_pause(self):
        child = {'pid': 123}
        limits = Mock()
        with patch.object(owner, 'observe', side_effect=[(v, {}) for v in [True, False, True, True, True]]) as measure, \
             patch.object(owner, 'status'), patch.object(owner.time, 'sleep') as sleep, \
             patch.object(owner.runtime.identity, 'process'), patch.object(owner.runtime, 'same_child', return_value=True):
            owner.wait_headroom(limits, 'transport', child)
        self.assertEqual(measure.call_count, 5)
        measure.assert_called_with(limits, child['pid'], admission=True)
        self.assertEqual(sleep.call_args_list, [call(10)] * 4)

    def test_queued_recovery_yields_to_existing_scoring_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            from json import dumps
            root = Path(directory)
            bag, own17 = root / 'bag', root / 'own17'
            existing = [dict(pid=i, started='fixture', command=str(i)) for i in (11, 17)]
            for folder, process in zip((bag, own17), existing):
                folder.mkdir()
                (folder / 'monitor.json').write_text(dumps(process))
            with patch.object(owner, 'LOCAL_PRIORITY', (bag, own17)), \
                 patch.object(owner.runtime.identity, 'process', side_effect={p['pid']: p for p in existing}.get):
                self.assertEqual(owner.local_priority_owner(), existing[0])
                (bag / 'owner-release.json').write_text(dumps(dict(state=owner.LOCAL_SUCCESS)))
                self.assertEqual(owner.local_priority_owner(), existing[1])
                (own17 / 'owner-release.json').write_text(dumps(dict(state=owner.LOCAL_SUCCESS)))
                self.assertIsNone(owner.local_priority_owner())
            (bag / 'owner-release.json').write_text(dumps(dict(state='terminal_failure')))
            with patch.object(owner, 'LOCAL_PRIORITY', (bag, own17)), \
                 patch.object(owner.runtime.identity, 'process', return_value=None):
                self.assertIsNone(owner.local_priority_owner())

    def test_disk_reserve_uses_only_distinct_existing_materialized_files(self):
        plan = {'output_reserve_bytes': 128 * 2**20}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report, artifacts = root / 'report', root / 'artifacts'
            report.mkdir()
            artifacts.mkdir()
            (report / 'part').write_bytes(b'fixture')
            (artifacts / 'alias').hardlink_to(report / 'part')
            with patch.multiple(owner, REPORT=report, ARTIFACTS=artifacts):
                self.assertEqual(owner.remaining_output(plan), plan['output_reserve_bytes'] - 7)
                (artifacts / 'unsafe').symlink_to(report / 'part')
                with self.assertRaisesRegex(ValueError, 'regular recovery output'):
                    owner.remaining_output(plan)


if __name__ == '__main__':
    unittest.main()
