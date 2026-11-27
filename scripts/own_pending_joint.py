"""Jointly fit four own-model corrections on the peer-calibrated ensemble."""
from pathlib import Path
import importlib.util
import numpy as np

import own_pending_three as previous
import own_session_contrast as contrast
from own_pending_three import joint, masked, ne, ret, blend, stable, save

PARENT = Path('experiments/OWN-calibration-peer-union-20261127.json')
OUT = Path('artifacts/own-pending-joint-20261127')
NAMES = ['masked', 'bayes', 'rbm', 'session']


def session_direction(selection, role):
    predictions = []
    for arm, receipt in zip(contrast.sf.ARMS, selection['arms'], strict=True):
        assert arm == receipt['arm'] and receipt['own_trained']
        root = contrast.sf.OUT/arm
        if role == 'qual' and receipt['selected'] == 'control':
            root = contrast.OUT/arm
        path = root/(role+'.npy')
        if role == 'probex':
            assert ne.sha(path) == receipt['probex_sha256']
        predictions.append(np.load(path).astype(float).clip(1, 5))
    return predictions[1]-predictions[0]


def development_matrix(src, ms, ss):
    ix = ret.map_rows()
    cols = joint.development(src, ix)
    arm = ms['arms']['A2e']
    anchor, label = masked.reference('A2e', ix)
    assert label == arm['reference']
    cols['masked'] = joint.read_float(masked.bayes.BANK/'076.f32', arm['column_sha256'])[ix].astype(float)-anchor
    cols['session'] = session_direction(ss, 'probex')
    return np.column_stack([cols[k] for k in NAMES])


def main():
    OUT.mkdir(exist_ok=True)
    save(OUT/'protocol.json', dict(columns=NAMES, parent_sha256=ne.sha(PARENT),
         rule='Fit all four own-model contrasts simultaneously using nonnegative ridge 100. Require lower pooled and at least four improved user folds. Freeze weights before qualifying export.'))
    parent = stable.read(PARENT)
    src = joint.inputs()
    ms = stable.read(Path('experiments/OWN-masked-family-selection-20261127.json'))
    ss = stable.read(contrast.OUT/'selection.json')
    assert ms['selected'] == 'A2e' and ss['selected'] == 'candidate'
    assert src['avg']['selected'] == 'candidate' and src['rbm']['selected'] == 'P4C'
    x = development_matrix(src, ms, ss)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    y = ne.history('probex', 'ratings').astype(float)
    fold = ne.user_folds(ne.history('probex', 'user_idxs'))
    held = base.copy()
    for k in range(5):
        val = fold == k
        held[val] += x[val] @ joint.fit(x[~val], (y-base)[~val])
    held = ne.clipped(held)
    ctrl = blend.metrics(base, y, fold)
    np.testing.assert_allclose(ctrl['folds'], parent['development']['folds'], rtol=0, atol=1e-12)
    candidate = blend.metrics(held, y, fold)
    ok = ret.qualifies(candidate, ctrl)
    weights = joint.fit(x, y-base)
    rec = dict(selected='candidate' if ok else 'control', columns=NAMES, weights=weights.tolist(),
               parent_sha256=parent['selected_sha256'], control=ctrl, candidate=candidate, qualifying_hashes={})
    if ok:
        np.save(OUT/'known-selected.npy', held)
        rec['known_sha256'] = ne.sha(OUT/'known-selected.npy')
    save(OUT/'selection.json', rec)
    if ok:
        del base, x, held, y, fold
        joint.await_freeze(masked.OUT)
        z = previous.masked_qual(ms)
        other = joint.qualifying(['bayes', 'rbm'], src)
        selected = joint.await_freeze(contrast.OUT)
        ds = session_direction(ss, 'qual')
        ref = stable.read(contrast.PARENT)
        base = joint.read_float(ref['qualifying_vector'], ref['selected_sha256'])
        np.testing.assert_array_equal(ne.clipped(base.astype(float)+ss['weight']*ds).astype('<f4'), selected)
        base = joint.read_float(parent['qualifying_vector'], parent['selected_sha256'])
        x = np.column_stack((z, other, ds))
        pred = ne.clipped(base.astype(float)+x@weights).astype('<f4')
        pred.tofile(OUT/'selected.f32')
        rec['qualifying_hashes']['selected'] = ne.sha(OUT/'selected.f32')
    save(OUT/'freeze.json', rec)
    if ok:
        ne.audit(OUT, ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify', ne.RANK/'evaluate.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(OUT, rec['qualifying_hashes'])


if __name__ == '__main__':
    main()
