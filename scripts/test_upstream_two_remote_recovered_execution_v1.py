"""Check the complete recovered TX300 gate and isolate the new study owner."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import upstream_two_remote_recovered_execution_v1 as recovered
import upstream_two_remote_trajectories_execution_v1 as original


class RecoveredOwnerTests(unittest.TestCase):
    def test_new_paths_do_not_change_the_running_queue(self):
        new = recovered.engine()
        self.assertIsNot(new, original)
        self.assertIsNot(new.study, original.study)
        self.assertNotEqual(new.REPORT, original.REPORT)
        self.assertNotEqual(new.study.ARTIFACTS, original.study.ARTIFACTS)
        self.assertEqual(new.PHASES['known'][0], new.study.FIT)
        self.assertEqual(new.study.incoming.__name__, recovered.incoming.__name__)
        self.assertEqual(new.LANES, original.LANES)
        self.assertEqual(new.BASELINE, original.BASELINE)

    def test_tx_recovery_requires_every_owned_phase_and_unchanged_archive_proof(self):
        source = recovered.incoming
        per_phase = ('transport', 'independent_admission')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            queue = root / 'queue'
            queue.mkdir()
            report = queue / 'return'
            report.mkdir()

            def write(path, value):
                payload = json.dumps(value).encode()
                path.write_bytes(payload)
                return hashlib.sha256(payload).hexdigest()

            baseline = source.tx.OLD_QUEUE / 'first-scientific-baseline.json'
            plan = {'baseline_sha256': source.tx.TERMINAL_RECEIPTS[baseline]}
            plan_digest = write(queue / 'plan.json', plan)
            ident = {'pid': 122}
            watch = {'pid': 128}
            write(queue / 'owner.json', ident)
            write(queue / 'watchdog-ready.json', watch)
            write(queue / 'owner-release.json', {'state': 'all_recovery_workers_terminal'})
            transport = report / 'transport-verification.json'
            independent = report / 'independent-verification.json'
            transport_digest = write(transport, {'fixture': 'archive'})
            all_pairs = ['fixture']
            independent_digest = write(independent, {'all_pairs': all_pairs,
                                                      'transport_verification_sha256': transport_digest})
            archive_map = {str(transport.relative_to(root)): transport_digest}
            proof_map = {str(independent.relative_to(root)): independent_digest}
            source_hashes = {**archive_map, **proof_map}
            for i, phase in enumerate(per_phase):
                cap = {'pid': 140 + i}
                evidence = queue / (phase + '-completion.json')
                digest = write(evidence, dict(worker=cap, source_sha256=[archive_map, proof_map][i]))
                source_hashes[str(evidence.relative_to(root))] = digest
                write(queue / (phase + '-gate.json'), dict(plan_sha256=plan_digest, phase=phase, worker=cap,
                                                           owner=ident, watchdog=watch,
                                                           predecessor_sha256=[{}, archive_map][i]))
            write(queue / 'completion.json', dict(state=source.tx_owner.COMPLETE, job=source.tx.JOB,
                                                   remote_commit=source.tx.REVISION, source_sha256=source_hashes,
                                                   all_pairs=all_pairs, qualifying_labels_read=False,
                                                   qualifying_scores_claimed=False, automatically_retried=False,
                                                   original_remote_resource_guarantees=False))
            with patch.object(source, 'ROOT', root), patch.object(source.original, 'ROOT', root), \
                 patch.multiple(source.tx, QUEUE=queue, REPORT=report), \
                 patch.object(source.tx_owner, 'engine_for_tx', return_value=SimpleNamespace(declaration=lambda: plan)), \
                 patch.object(source.original, 'require_terminal') as terminal:
                source.recovered_tx_attestation({})
                terminal.assert_called_once_with([{'pid': 140}, {'pid': 141}])
                transport.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Conflicting original source expectation'):
                    source.recovered_tx_attestation({})


if __name__ == '__main__':
    unittest.main()
