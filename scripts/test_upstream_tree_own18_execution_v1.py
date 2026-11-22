"""Focused owner gates and original resource supervision for own18."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import upstream_tree_own18_execution_v1 as owner


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


class OwnedExecutionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.report = self.root / 'owner'
        self.science = self.root / 'science'
        self.prior = self.root / 'tree-pair'
        self.admitted = self.root / 'tree-source'
        self.protocol = self.root / 'review.json'
        self.art = self.root / 'predictions'
        self.results = self.root / 'results'
        self.pair_results = self.root / 'tree-results'
        self.stack.enter_context(patch.multiple(owner, ROOT=self.root, REPORT=self.report, SCIENCE=self.science,
                                               PROTOCOL=self.protocol, RESULTS=self.results, ART=self.art))
        self.stack.enter_context(patch.multiple(owner.pair, REPORT=self.prior, SOURCE_REPORT=self.admitted,
                                               RESULTS=self.pair_results))

    def tree_receipts(self):
        proofs = {}
        for phase in owner.pair.PHASES:
            for path in (self.pair_results / (phase + '.json'), self.prior / (phase + '-resource-peaks.json')):
                write(path, {'phase': phase})
                proofs[str(path.relative_to(self.root))] = owner.sha(path)
            write(self.prior / (phase + '-ownership.json'), {'pid': 123, 'phase': phase})
        pair_proof = write(self.admitted / 'pair-admission.json',
                           dict(state=owner.pair.ADMITTED, qualifying_labels_read=False))
        done = write(self.prior / 'completion.json', dict(
            state=owner.pair.COMPLETE, production_pair_admitted=True, verification_sha256=owner.sha(pair_proof),
            qualifying_labels_read=False, completed_phase_and_observed_resource_proof_sha256=proofs))
        write(self.prior / 'owner-release.json',
              dict(state='all_original_scientific_roles_terminal_after_complete_selected_pair_replay'))
        return done

    def test_pair_requires_actual_receipts_and_terminal_scientific_work(self):
        with self.assertRaises(FileNotFoundError):
            owner.prerequisites()
        done = self.tree_receipts()
        with patch.object(owner.family, 'live_roles', return_value={'root': {}}):
            self.assertIsNone(owner.prerequisites())
        with patch.object(owner.family, 'live_roles', return_value={}):
            ready = owner.prerequisites()
            self.assertTrue(ready['start_calibration'])
            self.assertEqual(len(ready['source_sha256']), 15)
            corrupt = owner.read(done)
            corrupt['completed_phase_and_observed_resource_proof_sha256'].popitem()
            write(done, corrupt)
            with self.assertRaises(ValueError):
                owner.prerequisites()

    def test_skip_requires_original_strict_primary_and_terminal_release(self):
        write(self.prior / 'owner-release.json', dict(state='no_scientific_root_started'))
        write(self.prior / 'not-needed.json', dict(state='own17_primary_already_meets_original_target_no_tree_pair_started'))
        with patch.object(owner.pair, 'prerequisites', return_value=dict(start_followup=False, source_sha256={})):
            self.assertFalse(owner.prerequisites()['start_calibration'])
        with patch.object(owner.pair, 'prerequisites', return_value=dict(start_followup=True, source_sha256={})):
            with self.assertRaises(ValueError):
                owner.prerequisites()

    def test_terminal_pair_failure_is_not_a_success_or_a_missing_receipt(self):
        write(self.prior / 'owner-release.json', dict(state='no_live_original_scientific_roles_at_failure'))
        with self.assertRaisesRegex(ValueError, 'without completing'):
            owner.prerequisites()

    def test_remaining_reservation_includes_all_roots_and_rejects_alias(self):
        self.assertEqual(owner.output_remaining(), 320 * 2**20)
        for directory in (self.art, self.science, self.results):
            write(directory / 'output.json', {})
        self.assertEqual(owner.output_remaining(), 320 * 2**20 - 6)
        (self.art / 'alias').symlink_to(self.science / 'output.json')
        with self.assertRaises(ValueError):
            owner.output_remaining()

    def test_review_requires_exact_full_hashed_inventory(self):
        source = write(self.root / 'source', {'original': True})
        reviewed = dict(state=owner.REVIEWED, test_exit_code=0, test_count=16, production_source_admission_run=False,
                        production_models_fitted=0, qualifying_labels_read=False, review='manual_source_and_full_regression_complete',
                        source_sha256={'source': owner.sha(source)})
        write(self.protocol, reviewed)
        with patch.object(owner, 'source_files', return_value={source}):
            plan = owner.frozen_plan()
            owner.check_sources(plan)
            altered = dict(plan, source_sha256={'review.json': owner.sha(self.protocol)})
            with self.assertRaisesRegex(ValueError, 'inventory'):
                owner.check_sources(altered)
            write(source, {'original': False})
            with self.assertRaises(ValueError):
                owner.check_sources(plan)
            with self.assertRaises(ValueError):
                owner.frozen_plan()

    def test_receipt_rejects_changed_pre_output_and_incomplete_replay(self):
        write(self.report / 'plan.json', {})
        name, state = owner.SCIENCE_PROOFS['preaudit']
        path = self.science / name
        proof = dict(state=state, qualifying_labels_read=False, simplex_supports_examined=262143,
                     ridge_equations=19, all_six_vectors_bitwise=True)
        write(path, proof)
        receipt = owner.phase_receipt('preaudit')
        owner.validate_result('preaudit', receipt)
        write(path, dict(proof, simplex_supports_examined=131071))
        with self.assertRaises(ValueError):
            owner.validate_result('preaudit', receipt)
        with self.assertRaises(ValueError):
            owner.validate_result('preaudit', owner.phase_receipt('preaudit'))

    def test_canonical_strict_both_groups_and_primary_only(self):
        write(self.report / 'plan.json', {})
        name, state = owner.SCIENCE_PROOFS['canonical']
        groups = dict(source0=dict(rows=1408789, rmse=.85724), source1=dict(rows=1408342, rmse=.85724))
        results = [dict(candidate=name, groups=groups, prediction_sha256='a' * 64,
                        both_groups_below_target=True) for name in owner.CANDIDATES]
        proof = dict(state=state, primary=owner.CANDIDATES[0], groups=groups, both_groups_below_target=True,
                     prediction_sha256='a' * 64, results=results, official_or_untouched_test=False,
                     qualifying_labels_used_for_fitting_or_selection=False, all_six_vectors_independently_verified=True,
                     full_inherited_source_closure_rehashed=True, simplex_supports_examined=262143, ridge_equations=19,
                     bindings={})
        path = write(self.science / name, proof)
        owner.validate_result('canonical', owner.phase_receipt('canonical'))
        proof['groups']['source0']['rmse'] = .85725
        write(path, proof)
        with self.assertRaisesRegex(ValueError, 'Strict both-group'):
            owner.validate_result('canonical', owner.phase_receipt('canonical'))

    def test_cpu_runtime_enforces_cap_and_padded_independent_readmission(self):
        g = 2**30
        workers = {'1': dict(bytes=2*g, rss_bytes=3*g), '2': dict(bytes=21*g, rss_bytes=g)}
        control = owner.CPUControl.__new__(owner.CPUControl)
        control.root = {'pid': 1}
        control.repo = self.root
        control.baseline = dict(swap_used_bytes=g)
        memory = dict(compressor_bytes=4*g, swap_used_bytes=g+128*2**20)
        with patch.object(control, 'check'), patch.object(control, 'roles', return_value={}), \
                patch.object(control, 'reserve', return_value=owner.family.RESERVE), \
                patch.object(owner.family, 'measured', return_value=(workers, {1})), \
                patch.object(owner.supervision.memory, 'memory', return_value=memory), \
                patch.object(owner.shutil, 'disk_usage', return_value=type('Disk', (), {'free': 40*g})()):
            self.assertTrue(control.sample()[0])
            self.assertFalse(control.sample(readmission=True)[0])
            workers['2'] = dict(bytes=g, rss_bytes=21*g)
            self.assertFalse(control.sample(readmission=True)[0])
            workers['2']['rss_bytes'] -= 1
            self.assertTrue(control.sample(readmission=True)[0])
            workers['1']['rss_bytes'] += 1
            self.assertFalse(control.sample()[0])

    def test_audit_phase_gate_requires_every_preceding_proof(self):
        phase = 'audit'
        write(self.report / 'plan.json', {})
        baseline = write(self.report / 'first-scientific-baseline.json', {})
        monitor = write(self.report / 'monitor.json', dict(pid=8, started='parent', command='owner'))
        prereq = write(self.report / 'prerequisites.json', dict(start_calibration=True, qualifying_outcomes_read=False,
                                                               source_sha256={}))
        gate = write(self.report / (phase + '-gate.json'), dict(
            pid=9, phase=phase, command=owner.command(phase), execution_plan_sha256=owner.sha(self.report / 'plan.json'),
            owner_sha256=owner.sha(monitor), baseline_sha256=owner.sha(baseline), prerequisites_sha256=owner.sha(prereq),
            watchdog=dict(pid=10, ppid=8), predecessor_sha256={}))
        with patch.object(owner, 'BASELINE_SHA', owner.sha(baseline)), patch.object(owner, 'check_sources'), \
                patch.object(owner, 'verify_environment'), patch.object(owner.identity, 'same_owner', return_value=True), \
                patch.object(owner.identity, 'process', return_value={}):
            with self.assertRaisesRegex(ValueError, 'All earlier'):
                owner.phase_check(phase, dict(pid=9, ppid=8))
            ready = owner.read(gate)
            for previous in owner.PHASES[:3]:
                for path in owner.phase_evidence_paths(previous):
                    write(path, {})
                    ready['predecessor_sha256'][str(path.relative_to(self.root))] = owner.sha(path)
            write(gate, ready)
            owner.phase_check(phase, dict(pid=9, ppid=8))
            write(owner.phase_evidence_paths('preaudit')[1], {'changed': True})
            with self.assertRaisesRegex(ValueError, 'binding changed'):
                owner.phase_check(phase, dict(pid=9, ppid=8))

    def test_real_bootstrap_waits_for_gate_then_execs_in_same_process_group(self):
        import select

        scripts = Path(owner.__file__).parent
        env = dict(os.environ, PYTHONPATH=str(scripts))
        code = (
            'import sys; from pathlib import Path; import upstream_tree_own18_execution_v1 as e; '
            'e.REPORT=Path(sys.argv[1]); '
            'e.phase_check=lambda phase,captured: print("authorized",flush=True); '
            'e.command=lambda phase: [sys.executable,"-c",'
            '"import os; print(os.getpid(),os.getpgrp(),flush=True)"]; e.bootstrap("known")'
        )
        with subprocess.Popen([sys.executable, '-c', code, str(self.report)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                              env=env) as child:
            try:
                captured = owner.identity.process(child.pid)
                self.assertEqual(captured['pgid'], child.pid)
                write(self.report / 'known-ownership.json', captured)
                self.assertEqual(select.select([child.stdout], [], [], .2)[0], [])
                stdout, stderr = child.communicate(input=b'G', timeout=8)
                self.assertEqual(child.returncode, 0, stderr)
                self.assertEqual(stdout.decode().splitlines(), ['authorized', f'{child.pid} {child.pid}'])
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)

    def test_bootstrap_without_parent_byte_and_direct_worker_do_not_launch(self):
        scripts = Path(owner.__file__).parent
        env = dict(os.environ, PYTHONPATH=str(scripts))
        bootstrap = subprocess.run([sys.executable, str(scripts / 'upstream_tree_own18_execution_v1.py'),
                                    '--bootstrap', 'known'], input=b'', capture_output=True, env=env)
        self.assertNotEqual(bootstrap.returncode, 0)
        self.assertIn(b'Original owner dispatch never authorized', bootstrap.stderr)
        direct = subprocess.run([sys.executable, '-c',
                                 'from pathlib import Path; import sys; import upstream_tree_own18_worker_v1 as w; '
                                 'w.execution.REPORT=Path(sys.argv[1]); w.main("known")', str(self.report)],
                                capture_output=True, env=env)
        self.assertNotEqual(direct.returncode, 0)
        self.assertIn(b'known-ownership.json', direct.stderr)
        self.assertFalse(self.report.exists())


if __name__ == '__main__':
    unittest.main()
