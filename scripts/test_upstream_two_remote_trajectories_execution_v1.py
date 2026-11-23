"""Test production owner authorization and original local limits with fixtures."""

import fcntl
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import upstream_two_remote_trajectories_execution_v1 as owner


class OwnerTests(unittest.TestCase):
    def test_preflight_binds_full_baseline_and_caps(self):
        if not owner.BASELINE.is_file():
            self.skipTest('The original scientific baseline is coordinator-local evidence')
        plan = owner.declaration()
        self.assertEqual(plan['original_baseline_sha256'], owner.BASELINE_SHA)
        self.assertEqual(plan['worker_memory_limit_bytes'], 3 * 2**30)
        self.assertEqual(plan['aggregate_memory_limit_bytes'], 24 * 2**30)
        self.assertEqual(plan['headroom_samples'], 3)
        self.assertEqual(len(plan['original_local_lanes']), 2)

    def test_worker_eof_before_lanes_or_science(self):
        with patch.object(owner.sys, 'stdin', SimpleNamespace(buffer=BytesIO())), \
             patch.object(owner, 'require_lanes') as lanes:
            with self.assertRaisesRegex(ValueError, 'Actual owner authorization'):
                owner.science('known', [3, 4])
            lanes.assert_not_called()

    def test_both_original_locked_file_descriptions_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            primary, gpu = root / 'primary', root / 'gpu'
            with patch.object(owner, 'LANES', (primary, gpu)), primary.open('a') as first, gpu.open('a') as second:
                with self.assertRaisesRegex(ValueError, 'Both original'):
                    owner.require_lanes([first.fileno()])
                with self.assertRaisesRegex(ValueError, 'not locked'):
                    owner.require_lanes([first.fileno(), second.fileno()])
                for stream in (first, second):
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                owner.require_lanes([first.fileno(), second.fileno()])
                with self.assertRaisesRegex(ValueError, 'Exact original'):
                    owner.require_lanes([second.fileno(), first.fileno()])

    def test_initial_headroom_requires_three_successive_full_samples(self):
        def ready(*args):
            self.assertEqual(args[-2], owner.LIMIT)
            self.assertEqual(args[-1], owner.INVENTORY)
            return next(outcomes)

        outcomes = iter((True, False, True, True, True))
        with patch.object(owner.runtime, 'read'), patch.object(owner.FAMILY.resources, 'footprints'), \
             patch.object(owner.supervision.memory, 'memory'), patch.object(owner.shutil, 'disk_usage'), \
             patch.object(owner.runtime, 'ready', side_effect=ready) as measured, \
             patch.object(owner, 'remaining_output', return_value=owner.INVENTORY), \
             patch.object(owner, 'status'), patch.object(owner.time, 'sleep') as sleep:
            owner.headroom(lambda: None, 'known')
        self.assertEqual(measured.call_count, 5)
        self.assertEqual(sleep.call_count, 4)


if __name__ == '__main__':
    unittest.main()
