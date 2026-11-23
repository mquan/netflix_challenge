"""Exercise complete paired streaming against fixed synthetic native payloads."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import upstream_two_remote_trajectories_inputs_v1 as inputs


class QueryBlockTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        patcher = patch.multiple(inputs, ROOT=self.root, COUNTS={'probex': 4, 'qual': 3}, NATIVE_KNOWN_ROWS=6)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(inputs.sources, 'ROW_MAP', 'projection.npy')
        patcher.start()
        self.addCleanup(patcher.stop)
        self.guard = lambda: None
        self.bindings = {}
        self.map = np.array([4, 2, 0, 3], dtype='<i8')
        self.save('projection.npy', self.map)
        self.known = np.array([2., -4., 8., 4., 5., 6.], dtype='<f4')
        self.qual = np.array([4., -4., 8.], dtype='<f4')
        self.rows = [self.prepare(name) for name in ('native', 'alias')]
        self.records = inputs.verify_files(self.root, self.bindings, self.guard)

    def save(self, relative, values):
        path = self.root / relative
        np.save(path, values, allow_pickle=False)
        self.bindings[relative] = hashlib.sha256(path.read_bytes()).hexdigest()

    def prepare(self, name):
        paths = dict(probex=name + '-known.npy', qual=name + '-qual.npy')
        self.save(paths['probex'], self.known)
        self.save(paths['qual'], self.qual)
        expected = {
            query: hashlib.sha256(np.clip(values, 0, 6).tobytes()).hexdigest()
            for query, values in [('probex', self.known[self.map]), ('qual', self.qual)]
        }
        return dict(id=name, paired_files=paths, known_row_map='projection.npy', clipped_pair_sha256=expected)

    def read(self, query):
        return inputs.query_blocks(query, self.rows, self.rows[:1], self.records, self.guard)

    def test_complete_canonical_projection_and_qualifying_stream(self):
        with self.read('probex') as block:
            known = np.concatenate([block(0, 2), block(2, 4)])[:, 0]
        with self.read('qual') as block:
            qual = np.concatenate([block(0, 1), block(1, 3)])[:, 0]
        np.testing.assert_array_equal(known, np.clip(self.known[self.map], 0, 6))
        np.testing.assert_array_equal(qual, np.clip(self.qual, 0, 6))

    def test_alias_hashes_are_replayed_even_when_the_column_is_omitted(self):
        self.rows[1]['clipped_pair_sha256']['qual'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'changed for alias'):
            with self.read('qual') as block:
                self.assertEqual(block(0, 3).shape, (3, 1))

    def test_rejects_partial_and_skipped_population(self):
        with self.assertRaisesRegex(ValueError, 'was not consumed'):
            with self.read('qual') as block:
                block(0, 2)
        with self.assertRaisesRegex(ValueError, 'once in bounded order'):
            with self.read('qual') as block:
                block(1, 3)

    def test_rejects_replaced_original_file(self):
        path = self.root / self.rows[0]['paired_files']['qual']
        path.unlink()
        np.save(path, self.qual, allow_pickle=False)
        with self.assertRaisesRegex(ValueError, 'hashed identity'):
            with self.read('qual'):
                self.fail('Unbound replacement should prevent opening the query')


if __name__ == '__main__':
    unittest.main()
