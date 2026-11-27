"""Transfer movie-specific residual means and rating slopes from held-user Probe donors."""
import importlib.util
from pathlib import Path
import numpy as np
from gbdt_blend import load, PROBE
import own_anchor_context as ac
import own_cohort_calibration as cohort
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT = Path("artifacts/own-movie-slopes-20261127")
PARENT = Path("experiments/OWN-forecast-moments-20261127.json")


def statistics(items, score, residual, size):
    return np.stack([np.bincount(items, weights=v, minlength=size)
                     for v in (None, score, score**2, residual, score*residual)])


def predict(rows, base, folds, donor_stats, movie, anchor):
    size = donor_stats.shape[-1]
    pred = base.copy()
    for k in range(5):
        mask = folds == k
        ix = rows[mask]
        ids = movie[ix]
        x = anchor[ix] - 3.5
        donor = donor_stats.sum(axis=0) - donor_stats[k]
        target = statistics(ids, x, base[mask]-anchor[ix], size)
        n, m = donor[0], target[0]
        eff = n*m / np.maximum(n+m, 1)
        def coefficients(stats):
            mx, xx, my, xy = stats[1:] / np.maximum(stats[0], 1)
            var = np.maximum(xx-mx**2, 0)
            slope = (xy-mx*my)*eff / (var*eff+400)
            return my, mx, slope
        yd, xd, sd = coefficients(donor)
        yt, xt, st = coefficients(target)
        intercept = (yd-yt)*eff/(eff+300)
        delta = intercept[ids]+sd[ids]*(x-xd[ids])-st[ids]*(x-xt[ids])
        pred[mask] += .45*np.clip(delta, -.12, .12)
    return ne.clipped(pred)


def main():
    OUT.mkdir(exist_ok=True)
    parent = stable.read(PARENT)
    save(OUT/'protocol.json', dict(parent=ne.sha(PARENT), design="Movie-specific local linear regressions of star residual and forecast residual on common anchor. Exclude target user fold from donors. Use harmonic effective counts, 400 slope ridge, 300 mean shrinkage, 0.45 dose and 0.054 maximum update.", gate="Lower pooled and four improving development folds before audit."))
    folder = ne.ROOT/'own-joint-cohort-source-20261126'
    data_path = Path('data/processed/netflix.bin')
    assert ne.sha(data_path) == stable.read(folder/'manifest.json')['training_data_sha256']
    data = load(data_path)
    probe = data['probe']
    q = np.fromfile(folder/'zero-queries.bin', PROBE)
    assert len(q) == 2817131 and not q['rating'].any()
    movie = np.r_[probe['item'], q['item']].astype(int)
    anchor = cohort.reference(len(movie))
    n = len(probe)
    donor_fold = ne.user_folds(ac.old_probe()[0])
    ix = ret.map_rows()
    f = ne.user_folds(ne.history('probex','user_idxs'))
    np.testing.assert_array_equal(donor_fold[ix], f)
    y = probe['rating'].astype(float)
    stats = []
    for k in range(5):
        rows = np.flatnonzero(donor_fold == k)
        stats.append(statistics(movie[rows], anchor[rows]-3.5, y[rows]-anchor[rows], data['items']+1))
    stats = np.stack(stats)
    known = Path(parent['known_vector'])
    assert ne.sha(known) == parent['known_sha256']
    base = np.load(known)
    held = predict(ix, base, f, stats, movie, anchor)
    ctrl = blend.metrics(base, y[ix], f)
    np.testing.assert_allclose(ctrl['folds'], parent['development']['folds'], rtol=0, atol=1e-12)
    cand = blend.metrics(held, y[ix], f)
    ok = ret.qualifies(cand, ctrl)
    rec = dict(selected='candidate' if ok else 'control', control=ctrl, candidate=cand,
               parent_sha256=parent['selected_sha256'], qualifying_hashes={})
    save(OUT/'selection.json', rec)
    print(rec, flush=True)
    if ok:
        p = Path(parent['qualifying_vector'])
        assert ne.sha(p) == parent['selected_sha256']
        qp = predict(np.arange(n,len(movie)), np.fromfile(p,'<f4').astype(float),
                     ne.user_folds(ne.history('qual','user_idxs')), stats, movie, anchor)
        qp.astype('<f4').tofile(OUT/'selected.f32')
        np.save(OUT/'known-selected.npy', held)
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
