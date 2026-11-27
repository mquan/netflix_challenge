"""Reweight the three recent corrections after their separate user-fold screens."""
from pathlib import Path
import importlib.util
import numpy as np
import own_calibration_groups as groups

PARENT = 'local-ordinal'
STAGES = ['calibration-peer-union', 'recent-taste', 'popularity-response', PARENT]
PAIRS = list(zip(STAGES[:-1], STAGES[1:]))
OUT = Path('artifacts/own-local-calibration-weights-20261127')
RULE = ('Fit one additional weight for each of the three consecutive corrections, using ridge '
        '12 per independent user fold and bounds [-0.35,0.75]. Apply the median among training '
        'folds to each held fold and the overall median to qualifying. Require lower pooled RMSE '
        'and four improved development folds before opening the qualifying scores.')


def main():
    for before, after in PAIRS:
        assert groups.read(before)['selected_sha256'] == groups.read(after)['parent_sha256']
    groups.run(PARENT, PAIRS, OUT, RULE)
    freeze = groups.stable.read(OUT/'freeze.json')
    selected = freeze['selected'] == 'candidate'
    receipt = Path('experiments/OWN-local-calibration-weights-20261127.json')
    if not selected:
        groups.save(receipt, freeze)
        return
    parent = groups.read(PARENT)
    files = [groups.vector(name, False) for name in STAGES]
    frozen = np.memmap(OUT/'selected.f32', '<f4', 'r')
    for start in range(0, len(frozen), 8192):
        sl = slice(start, start+8192)
        q = files[-1][sl].copy()
        for i, w in enumerate(freeze['weights']):
            q += w*(files[i+1][sl]-files[i][sl])
        np.testing.assert_array_equal(groups.ne.clipped(q).astype('<f4'), frozen[sl])
    spec = importlib.util.spec_from_file_location('verify', groups.ne.RANK/'evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    audit = mod.verify_audit(OUT, freeze['qualifying_hashes'])['selected']
    groups.save(receipt, dict(model='Reweighted local taste, popularity and ordinal calibration',
                development=freeze['candidate'], qualifying=audit, weights=freeze['weights'],
                groups=PAIRS, parent_sha256=parent['selected_sha256'], protocol=RULE,
                selected_sha256=freeze['qualifying_hashes']['selected'], reconstructed_rows=len(frozen),
                different_float32_values=0, qualifying_vector=str(OUT/'selected.f32'),
                known_vector=str(OUT/'known-selected.npy'), known_sha256=groups.ne.sha(OUT/'known-selected.npy')))


if __name__ == '__main__':
    main()
