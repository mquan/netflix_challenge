"""Test positive squared-error session weights by the size of a user's query-day slate."""
from pathlib import Path
import importlib.util
import numpy as np
import own_session_transfer as fixed
from own_session_contrast import sf
from own_session_transfer import blend, ne, ret, save, stable

OUT = Path('artifacts/own-session-size-transfer-20261127')
RECEIPT = Path('experiments/OWN-session-size-transfer-20261127.json')


def groups(role):
    users = ne.history(role, 'user_idxs').astype(np.int64)
    dates = ne.history(role, 'dates')
    assert dates.min() >= 0 and dates.max() < 4096
    _, index, counts = np.unique(users * 4096 + dates, return_inverse=True, return_counts=True)
    return np.digitize(counts[index], [2, 4, 8, 16])


def main():
    parent = stable.read(fixed.PARENT)
    arm = sf.OUT / 'same-day'
    source = stable.read(arm / 'selection.json')
    assert source['own_trained'] and ne.sha(arm / 'probex.npy') == source['probex_sha256']
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    delta = np.load(arm / 'probex.npy').astype(float).clip(1, 5) - base
    y = ne.history('probex', 'ratings').astype(float)
    folds = ne.user_folds(ne.history('probex', 'user_idxs'))
    bins = groups('probex')

    def fit(mask):
        count = np.bincount(bins[mask], weights=delta[mask]**2, minlength=5)
        gain = np.bincount(bins[mask], weights=(y[mask]-base[mask])*delta[mask], minlength=5)
        return (gain / (count+50)).clip(0, 1)

    pred = base.copy()
    for k in range(5):
        val = folds == k
        pred[val] += delta[val] * fit(~val)[bins[val]]
    pred = ne.clipped(pred)
    control = blend.metrics(base, y, folds)
    np.testing.assert_allclose(control['folds'], parent['development']['folds'], atol=1e-12, rtol=0)
    score = blend.metrics(pred, y, folds)
    weights = fit(slice(None))
    rec = dict(model='Squared-error session factor by query-day slate size', parent_sha256=parent['selected_sha256'],
               source_development_sha256=source['probex_sha256'], size_lower_bounds=[1,2,4,8,16],
               development_rows=np.bincount(bins, minlength=5).tolist(), weights=weights.tolist(),
               control=control, candidate=score, accepted=bool(ret.qualifies(score, control)))
    if rec['accepted']:
        OUT.mkdir(exist_ok=True)
        q = fixed.joint.read_float(parent['qualifying_vector'], parent['selected_sha256']).astype(float)
        path = fixed.contrast.OUT/'same-day'/'qual.npy'
        rec['source_qualifying_sha256'] = ne.sha(path)
        assert rec['source_qualifying_sha256'] == '070b3a73cf2c1c9098c32df622b8e3f6203a3c58a712e3c5e28a07a1b971c2a1'
        raw = np.load(path).astype(float).clip(1, 5)
        target = OUT/'selected.f32'
        ne.clipped(q+(raw-q)*weights[groups('qual')]).astype('<f4').tofile(target)
        np.save(OUT/'known-selected.npy', pred)
        rec.update(qualifying_vector=str(target), selected_sha256=ne.sha(target), known_vector=str(OUT/'known-selected.npy'),
                   known_sha256=ne.sha(OUT/'known-selected.npy'), development=score)
        hashes = {'selected': rec['selected_sha256']}
        save(OUT/'freeze.json', dict(**rec, qualifying_hashes=hashes))
        ne.audit(OUT, ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify', ne.RANK/'evaluate.py')
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        rec['qualifying'] = verifier.verify_audit(OUT, hashes)['selected']
    save(RECEIPT, rec)


if __name__ == '__main__':
    main()
