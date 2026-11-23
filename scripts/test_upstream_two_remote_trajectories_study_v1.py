"""Run the owned-worker stage functions on matched synthetic inputs end to end."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import upstream_two_remote_trajectories_study_v1 as study


class StudyTests(unittest.TestCase):
    def test_owned_predecessor_digests_and_complete_compact_replay(self):
        counts = dict(probex=150, qual=91)
        rng = np.random.default_rng(600)
        guard = lambda extra_disk_bytes=0: None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            bindings = {}

            def register(name):
                bindings[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()

            def save(name, values):
                np.save(root / name, values, allow_pickle=False)
                register(name)

            expected = dict(labels='labels.npy', groups='groups.npy', control='B391.f32')
            save(expected['labels'], rng.integers(1, 6, size=counts['probex']).astype('<f8'))
            save(expected['groups'], np.tile(np.arange(10, dtype='i1'), 15))
            np.full(counts['probex'], 3.5, dtype='<f4').tofile(root / expected['control'])
            register(expected['control'])
            row_map = 'projection.npy'
            projection = rng.permutation(170)[:counts['probex']].astype('<i8')
            save(row_map, projection)
            candidates = []
            for column in range(3):
                native = rng.uniform(0.5, 5.5, 170).astype('<f4')
                qual = rng.uniform(0.5, 5.5, counts['qual']).astype('<f4')
                paths = dict(probex=f'known-{column}.npy', qual=f'qual-{column}.npy')
                save(paths['probex'], native)
                save(paths['qual'], qual)
                compact = f'compact-{column}.npz'
                np.savez_compressed(root / compact, probex=native[projection], qual=qual)
                register(compact)
                hashes = {query: hashlib.sha256(values.tobytes()).hexdigest()
                          for query, values in (('probex', native[projection]), ('qual', qual))}
                candidates.append(dict(id=str(column), paired_files=paths, compact_pair=compact,
                                       known_row_map=row_map, clipped_pair_sha256=hashes))
            records = study.inputs.verify_files(root, bindings, guard)
            report = root / 'report'
            artifacts = root / 'artifacts'
            paths = dict(ROOT=root, REPORT=report, ARTIFACTS=artifacts, FIT=report / 'known.json',
                         FREEZE=report / 'frozen.json', PROOF=report / 'independent.json',
                         WEIGHTS=artifacts / 'weights.npy', KNOWN=artifacts / 'known.f32',
                         QUAL=artifacts / 'qual.f32')
            with patch.multiple(study, **paths), \
                 patch.object(study, 'source_data', return_value=(candidates, candidates, [], expected, bindings, records)), \
                 patch.multiple(study.inputs, ROOT=root, COUNTS=counts, NATIVE_KNOWN_ROWS=170), \
                 patch.multiple(study.replay, ROOT=root, COUNTS=counts), \
                 patch.object(study.incoming, 'ROW_MAP', row_map):
                fit = study.fit(guard)
                self.assertTrue(study.FIT.exists())
                self.assertFalse(study.QUAL.exists())
                with self.assertRaisesRegex(ValueError, 'expected hash mismatch'):
                    study.freeze('a' * 64, guard)
                self.assertFalse(study.QUAL.exists())
                frozen = study.freeze(fit['sha256'], guard)
                proof = study.independent(fit['sha256'], frozen['sha256'], guard)
                result = study.incoming.runtime.read(Path(proof['path']))
                self.assertEqual(result['state'], study.PROOF_STATE)
                self.assertEqual(result['known_rows'], counts['probex'])
                self.assertEqual(result['qualifying_rows'], counts['qual'])
                self.assertEqual(result['equations']['equations'], 20)
                self.assertFalse(result['qualifying_labels_read'])
                with self.assertRaisesRegex(ValueError, 'partial remote study retained'):
                    study.fit(guard)


if __name__ == '__main__':
    unittest.main()
