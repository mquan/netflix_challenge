"""Test the masked-history correction jointly with one or two trained Bayesian seeds."""
import argparse
from pathlib import Path

import numpy as np

import own_bayes_single_transfer as single
from own_early_integrated import evaluate
from own_epoch23_session_masked import MASK, previous, masked
from own_integrated_anchor import freeze, joint, ne, ret, save, stable
from own_regularization_bayes_mean import PARENT, SCREEN, average

ROOT = Path('artifacts/own-masked-bayesian-pair-20261127')
RESULT = Path('experiments/OWN-masked-bayesian-pair-screen-20261127.json')
SEEDS = {'B3': ['B3'], 'mean': ['B3', 'B4']}


def screen():
    parent, _, base, directions, y, folds, control = single.development_inputs(PARENT)
    selection = stable.read(MASK)
    assert selection['selected'] == 'A2e'
    arm = selection['arms']['A2e']
    ix = ret.map_rows()
    ref, label = masked.reference('A2e', ix)
    assert label == arm['reference']
    delta = joint.read_float(masked.bayes.BANK/'076.f32', arm['column_sha256'])[ix].astype(float) - ref
    masked_score = evaluate(base, delta[:, None], y, folds)[2]
    bayesian = stable.read(SCREEN)
    assert bayesian['parent_sha256'] == parent['selected_sha256']
    arms = {}
    for name, seeds in SEEDS.items():
        x = np.column_stack((delta, np.mean([directions[s] for s in seeds], axis=0)))
        held, weights, score = evaluate(base, x, y, folds)
        controls = [control, masked_score, bayesian['arms'][name]['score']]
        accepted = all(ret.qualifies(score, c) for c in controls)
        receipt = dict(weights=weights.tolist(), development=score, accepted=bool(accepted))
        if accepted:
            folder = ROOT/name
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/'known.npy'
            np.save(path, held)
            receipt.update(known_vector=str(path), known_sha256=ne.sha(path))
        arms[name] = receipt
    save(RESULT, dict(parent_sha256=parent['selected_sha256'], masked_screen_sha256=ne.sha(MASK),
                      bayes_screen_sha256=ne.sha(SCREEN), masked_score=masked_score, arms=arms))
    print([(k, r['accepted'], r['development']['pooled']) for k, r in arms.items()])


def export(name):
    decision = stable.read(RESULT)
    rec = decision['arms'][name]
    if not rec['accepted']:
        return
    assert ne.sha(MASK) == decision['masked_screen_sha256'] and ne.sha(SCREEN) == decision['bayes_screen_sha256']
    parent = stable.read(PARENT)
    assert parent['selected_sha256'] == decision['parent_sha256']
    q = joint.read_float(parent['qualifying_vector'], parent['selected_sha256']).astype(float)
    assert ne.sha(rec['known_vector']) == rec['known_sha256']
    held = np.load(rec['known_vector'])
    joint.await_freeze(masked.OUT)
    md = previous.masked_qual(stable.read(MASK))
    bayesian = stable.read(SCREEN)['arms']
    anchor_hash = stable.read(single.bayes.blend.OUT/'ablation-06/freeze.json')['qual_sources']['bayes']['sha256']
    anchor = joint.read_float(ret.OUT/'bayes/model.f32', anchor_hash)
    directions = []
    for seed in SEEDS[name]:
        receipt = stable.read(Path(f'experiments/OWN-regularization-bayes-{seed.lower()}-transfer-20261127.json'))
        assert receipt['parent_sha256'] == parent['selected_sha256']
        folder = average.OUT if seed == 'B3' else single.bayes.OUT
        d = joint.read_float(folder/'model.f32', receipt['source_sha256']).astype(float) - anchor
        solo = joint.read_float(receipt['qualifying_vector'], receipt['selected_sha256'])
        np.testing.assert_array_equal(ne.clipped(q + bayesian[seed]['weights'][0]*d).astype('<f4'), solo)
        directions.append(d)
    raw = np.mean(directions, axis=0)
    w = np.array(rec['weights'])
    rec.update(model=__doc__, parent_sha256=parent['selected_sha256'], screen_sha256=ne.sha(RESULT))
    # Reuse the scalar export audit with a unit multiplier through its bounded coefficient.
    freeze(ROOT/name, rec, held, q, 4*(md*w[0] + raw*w[1]), np.array([.25]),
           design=lambda role: np.ones((len(q), 1)))
    save(Path(f'experiments/OWN-masked-bayesian-{name}-20261127.json'), rec)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', choices=SEEDS)
    args = parser.parse_args()
    export(args.export) if args.export else screen()
