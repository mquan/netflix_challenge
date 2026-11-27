"""Reweight the three recent corrections after their separate user-fold screens."""
from pathlib import Path
import importlib.util
import numpy as np
import own_calibration_groups as groups

PARENT = 'local-ordinal'
STAGES = ['calibration-peer-union', 'recent-taste', 'popularity-response', PARENT]
OUT = Path('artifacts/own-local-calibration-weights-20261127')
RULE = ('Fit one additional weight for each of the three consecutive corrections, using ridge '
        '12 per independent user fold and bounds [-0.35,0.75]. Apply the median among training '
        'folds to each held fold and the overall median to qualifying. Require lower pooled RMSE '
        'and four improved development folds before opening the qualifying scores.')


def run(stages, output, rule, receipt, model):
    pairs = list(zip(stages[:-1],stages[1:]))
    for before, after in pairs:
        assert groups.read(before)['selected_sha256'] == groups.read(after)['parent_sha256']
    groups.run(stages[-1], pairs, output, rule)
    freeze = groups.stable.read(output/'freeze.json')
    selected = freeze['selected'] == 'candidate'
    if not selected:
        groups.save(receipt, freeze)
        return
    parent = groups.read(stages[-1])
    files = [groups.vector(name, False) for name in stages]
    frozen = np.memmap(output/'selected.f32', '<f4', 'r')
    for start in range(0, len(frozen), 8192):
        sl = slice(start, start+8192)
        q = files[-1][sl].copy()
        for i, w in enumerate(freeze['weights']):
            q += w*(files[i+1][sl]-files[i][sl])
        np.testing.assert_array_equal(groups.ne.clipped(q).astype('<f4'), frozen[sl])
    spec = importlib.util.spec_from_file_location('verify', groups.ne.RANK/'evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    audit = mod.verify_audit(output, freeze['qualifying_hashes'])['selected']
    groups.save(receipt, dict(model=model,
                development=freeze['candidate'], qualifying=audit, weights=freeze['weights'],
                groups=pairs, parent_sha256=parent['selected_sha256'], protocol=rule,
                selected_sha256=freeze['qualifying_hashes']['selected'], reconstructed_rows=len(frozen),
                different_float32_values=0, qualifying_vector=str(output/'selected.f32'),
                known_vector=str(output/'known-selected.npy'), known_sha256=groups.ne.sha(output/'known-selected.npy')))


def main():
    run(STAGES, OUT, RULE, Path('experiments/OWN-local-calibration-weights-20261127.json'),
        'Reweighted local taste, popularity and ordinal calibration')


if __name__ == '__main__':
    main()
