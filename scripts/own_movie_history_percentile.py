"""Cross-fit a movie-specific residual curve over its historical rating volume."""
from pathlib import Path
import importlib.util

import numpy as np

from own_epoch23_factor_regularization import RESULT as PARENT
from own_integrated_anchor import blend, joint, ne, ret, save, stable

ROOT = Path('artifacts/own-movie-history-percentile-20261127')
RESULT = Path('experiments/OWN-movie-history-percentile-20261127.json')
BINS = 9
PENALTY = 400.


def positions(train, query, pooled=False):
    movies = ne.history(train, 'item_idxs')
    dates = ne.history(train, 'dates')
    counts = ne.history(train, 'item_cnts')
    months = max(int(dates.max()), int(ne.history(query, 'dates').max())) // 28 + 1
    hist = np.zeros((len(counts), months), dtype=np.int64)
    for start in range(0, len(dates), 1_000_000):
        sl = slice(start, start + 1_000_000)
        group = movies[sl].astype(np.int64)*months + dates[sl]//28
        hist += np.bincount(group, minlength=hist.size).reshape(hist.shape)
    np.testing.assert_array_equal(hist.sum(axis=1), counts)
    item = ne.history(query, 'item_idxs').astype(np.int64)
    day = ne.history(query, 'dates').astype(np.int64)
    month = day//28
    freq = hist[item, month]
    before = np.cumsum(hist, axis=1)[item, month] - freq
    pct = (before + freq*((day%28+.5)/28) + .5)/(counts[item] + 1.)
    if pooled:
        # Compare the current arrival rate with the preceding three 28-day periods.
        cumulative = np.cumsum(hist, axis=1)
        past = np.where(month>=4,cumulative[item,np.maximum(month-4,0)],0)
        momentum = np.tanh(np.log((freq+3)/((before-past)/3+3)))
        t = 2*pct - 1
        return np.column_stack((t,t*t-1/3,momentum,momentum*t))
    pos = np.clip(pct*(BINS-1), 0, BINS-1)
    lo = np.minimum(pos.astype(int), BINS-2)
    return item*BINS + lo, pos-lo, len(counts)*BINS


def fit(ids, frac, e, size):
    # Smooth nearby positions by linear interpolation. Shrink residual means toward zero.
    starts = np.bincount(ids, weights=1-frac, minlength=size)
    ends = np.bincount(ids+1, weights=frac, minlength=size)
    sums = np.bincount(ids, weights=(1-frac)*e, minlength=size)
    sums += np.bincount(ids+1, weights=frac*e, minlength=size)
    means = sums/(starts+ends+PENALTY)
    # Remove the film's common offset to isolate temporal shape.
    means = means.reshape(-1,BINS)
    mass = (starts+ends).reshape(-1,BINS)
    return (means-(means*mass).sum(axis=1,keepdims=True)/np.maximum(mass.sum(axis=1,keepdims=True),1)).ravel()


def predict(base, ids, frac, w):
    return ne.clipped(base + (1-frac)*w[ids] + frac*w[ids+1])


def main(pooled=False):
    root = ROOT.with_name(ROOT.name.replace('percentile','arrival-rate')) if pooled else ROOT
    result = RESULT.with_name(RESULT.name.replace('percentile','arrival-rate')) if pooled else RESULT
    parent = stable.read(PARENT)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    y = ne.history('probex','ratings').astype(float)
    folds = ne.user_folds(ne.history('probex','user_idxs'))
    if pooled:
        x = positions('trainx','probex',True)
        x = np.column_stack((x,x*(base[:,None]-3.6)))
        def coefficients(mask):
            z = x[mask]
            return np.linalg.solve(z.T@z + 1000*np.eye(z.shape[1]), z.T@(y-base)[mask])
    else:
        ids, frac, size = positions('trainx', 'probex')
    held = np.empty_like(base)
    residual = y-base
    for fold in range(5):
        val = folds == fold
        if pooled:
            held[val] = ne.clipped(base[val] + x[val]@coefficients(~val))
        else:
            w = fit(ids[~val], frac[~val], residual[~val], size)
            held[val] = predict(base[val], ids[val], frac[val], w)
    score = blend.metrics(held, y, folds)
    control = blend.metrics(base, y, folds)
    np.testing.assert_allclose(control['folds'], parent['development']['folds'], atol=1e-12,rtol=0)
    rec = dict(model=__doc__, penalty=PENALTY, bins=BINS, parent_sha256=parent['selected_sha256'],
               development=score, control=control, accepted=bool(ret.qualifies(score,control)))
    if pooled:
        rec.update(model='Pooled movie rating-age and arrival-rate correction with forecast interactions', penalty=1000)
        rec.pop('bins')
    if rec['accepted']:
        root.mkdir(exist_ok=True)
        q = joint.read_float(parent['qualifying_vector'], parent['selected_sha256']).astype(float)
        path = root/'selected.f32'
        if pooled:
            w = coefficients(slice(None))
            z = positions('fulltrain','qual',True)
            z = np.column_stack((z,z*(q[:,None]-3.6)))
            def forecast(sl):
                return ne.clipped(q[sl]+z[sl]@w)
        else:
            w = fit(ids, frac, residual, size)
            np.testing.assert_array_equal(ne.history('trainx','iidx_to_iid'),ne.history('fulltrain','iidx_to_iid'))
            ids, frac, qsize = positions('fulltrain','qual')
            assert size == qsize
            def forecast(sl):
                return predict(q[sl],ids[sl],frac[sl],w)
        forecast(slice(None)).astype('<f4').tofile(path)
        np.save(root/'weights.npy', w)
        np.save(root/'known-selected.npy', held)
        hashes = dict(selected=ne.sha(path))
        rec.update(weights_sha256=ne.sha(root/'weights.npy'), qualifying_hashes=hashes,
                   qualifying_vector=str(path), selected_sha256=hashes['selected'],
                   known_vector=str(root/'known-selected.npy'), known_sha256=ne.sha(root/'known-selected.npy'))
        save(root/'freeze.json',rec)
        stored = joint.read_float(path, hashes['selected'])
        for start in range(0,len(q),4096):
            sl = slice(start,start+4096)
            np.testing.assert_array_equal(stored[sl],forecast(sl).astype('<f4'))
        ne.audit(root,ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        rec.update(qualifying=verifier.verify_audit(root,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)
    save(result,rec)
    print(rec['accepted'],score,rec.get('qualifying'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pooled', action='store_true')
    main(parser.parse_args().pooled)
