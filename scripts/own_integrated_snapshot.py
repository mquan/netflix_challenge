"""Test an equal epoch-17/23 snapshot average against the later integrated model."""
from pathlib import Path
import numpy as np
import own_early_integrated as early
from own_early_integrated import integrated, joint, ne, ret, save, stable

RECEIPT = Path('experiments/OWN-integrated-snapshot-screen-20261127.json')


def inputs():
    arm = stable.read(integrated.OUT/'selection.json')['arms']['I2R']
    ref = stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs'][arm['anchor']]
    parent = stable.read(early.PARENT)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    rows = ret.map_rows()
    anchor = joint.read_float(ref['vector'],arm['reference_sha256'])[rows].astype(float)
    saved = stable.read(Path('experiments/OWN-early-integrated-epoch17-screen-20261127.json'))
    older = joint.read_float(integrated.OUT/'stage-0.f32',saved['source_sha256'])[rows].astype(float)
    later = joint.read_float(integrated.bayes.BANK/'051.f32',arm['source_sha256'])[rows].astype(float)
    y = ne.history('probex','ratings').astype(float)
    folds = ne.user_folds(ne.history('probex','user_idxs'))
    return parent, saved, arm, base, anchor, older, later, y, folds


def main():
    parent, saved, arm, base, anchor, older, later, y, folds = inputs()
    results = {}
    for name, raw in [('epoch17',older), ('epoch23',later), ('mean',(older+later)/2)]:
        _, weights, score = early.evaluate(base,(raw-anchor)[:,None],y,folds)
        results[name] = dict(weight=weights.item(), score=score)
    np.testing.assert_allclose(results['epoch17']['score']['folds'],saved['candidate']['folds'],rtol=0,atol=1e-12)
    solo = stable.read(early.OUT/'integrated'/'screen.json')
    np.testing.assert_allclose(results['epoch23']['score']['folds'],solo['candidate']['folds'],rtol=0,atol=1e-12)
    accepted = all(ret.qualifies(results['mean']['score'],results[key]['score']) for key in ('epoch17','epoch23'))
    save(RECEIPT,dict(parent_sha256=parent['selected_sha256'], epoch17_sha256=saved['source_sha256'],
                      epoch23_sha256=arm['source_sha256'],results=results,accepted=bool(accepted)))
    print(results['mean'],accepted)


if __name__ == '__main__':
    main()
