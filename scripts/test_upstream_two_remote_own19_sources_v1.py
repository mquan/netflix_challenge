"""Test full remote component admission and retain all eighteen older families."""

import unittest
from unittest.mock import patch

import upstream_two_remote_own19_sources_v1 as provider


class ProviderTests(unittest.TestCase):
    def proof(self):
        ids = [f'weekend:original-{i}' for i in range(51)]
        proof = dict(state=provider.remote.PROOF_STATE, qualifying_labels_read=False,
                     complete_compact_replay=True, all_columns=ids,
                     known_rows=provider.COUNTS['known'], qualifying_rows=provider.COUNTS['qualifying'],
                     retained=ids[:-2], aliases=[dict(id=i, alias_of=ids[0]) for i in ids[-2:]],
                     equations=dict(equations=250),
                     outputs={query: dict(path=str(path), bytes=provider.COUNTS[query] * 4, sha256='a' * 64)
                              for query, path in [('known', provider.remote.KNOWN), ('qualifying', provider.remote.QUAL)]})
        return proof, ids

    def test_requires_both_complete_population_outputs(self):
        proof, ids = self.proof()
        output = provider.paired_output(proof, ids)
        self.assertEqual(output['qualifying']['format'], 'raw')
        proof['outputs']['qualifying']['bytes'] -= 4
        with self.assertRaisesRegex(ValueError, 'complete original remote raw'):
            provider.paired_output(proof, ids)

    def test_rejects_dropped_alias_and_missing_equation(self):
        for mutation in ('alias', 'equation', 'order'):
            with self.subTest(mutation=mutation):
                proof, ids = self.proof()
                if mutation == 'alias':
                    proof['aliases'].pop()
                elif mutation == 'equation':
                    proof['equations']['equations'] -= 1
                else:
                    proof['retained'].reverse()
                with self.assertRaisesRegex(ValueError, 'pair aliases and every independent'):
                    provider.paired_output(proof, ids)

    def test_preserves_every_base_family_and_unconditional_fixed_remote_addition(self):
        rows = [dict(id=i) for i in provider.BASE_IDS]
        proof, ids = self.proof()
        controls = provider.paired_output(proof, ids)
        with patch.object(provider, 'seed_previous', return_value=(rows, {})), \
             patch.object(provider, 'load_remote', return_value=({}, controls)), \
             patch.object(provider.previous, 'verify_bindings') as verify:
            result, bindings, control = provider.declaration(lambda: None)
        self.assertEqual(result[:18], rows)
        self.assertEqual(len(result), 19)
        self.assertEqual(result[18]['id'], provider.FAMILY_ID)
        self.assertEqual(result[18]['qualifying_prediction'], str(provider.remote.QUAL.relative_to(provider.ROOT)))
        self.assertEqual(control, controls)
        verify.assert_called_once()
        self.assertTrue(any('sources_v1.py' in path for path in bindings))


if __name__ == '__main__':
    unittest.main()
