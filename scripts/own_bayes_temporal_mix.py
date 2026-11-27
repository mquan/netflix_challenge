"""Condition the relative B3/B4 mixture on the duration of the user's rating history."""
from pathlib import Path
import numpy as np
from own_bayes_single_transfer import RECEIPT, blend, development_inputs, ne, ret, save, stable

OUT = Path('experiments/OWN-bayes-temporal-mix-screen-20261127.json')


def history_span(role):
    split = 'trainx' if role == 'probex' else 'fulltrain'
    counts = ne.history(split,'user_cnts')
    dates = ne.history(split,'dates')
    ends = np.cumsum(counts,dtype=np.int64)
    assert ends[-1] == len(dates)
    present = counts > 0
    starts = (ends-counts)[present]
    span = np.zeros(len(counts))
    span[present] = np.maximum.reduceat(dates,starts)-np.minimum.reduceat(dates,starts)
    return np.tanh(np.log((1+span[ne.history(role,'user_idxs')])/366.))


def main(export=False):
    parent, _, base, directions, y, folds, _ = development_inputs()
    a, b = directions['B3'], directions['B4']
    mean = (a+b)/2
    spread = (b-a)/2
    duration = history_span('probex')
    x = np.column_stack((mean,spread*duration))
    def fit(mask):
        z = x[mask]
        common, slope = np.linalg.solve(z.T@z+np.diag([100,400]), z.T@(y-base)[mask])
        common = np.clip(common,0,1)
        return float(common), float(np.clip(slope,-common,common))
    held = base.copy()
    for k in range(5):
        val = folds==k
        common, slope = fit(~val)
        held[val] += common*mean[val]+slope*spread[val]*duration[val]
    score = blend.metrics(ne.clipped(held),y,folds)
    ref = stable.read(RECEIPT)
    assert ref['parent_sha256']==parent['selected_sha256']
    fixed = ref['arms']['mean']['score']
    accepted = ret.qualifies(score,fixed)
    rec = dict(model='Mean B3/B4 correction plus B4 minus B3 weighted by training history duration',
                  parent_sha256=parent['selected_sha256'],source_screen_sha256=ne.sha(RECEIPT),
                  fixed=fixed,candidate=score,weights=list(fit(slice(None))),accepted=bool(accepted))
    if not export:
        save(OUT,rec)
        return
    assert stable.read(OUT)==rec
    if not accepted:
        return
    import importlib.util
    import own_bayes_average as average
    import own_bayes_contrast as bayes
    from own_session_transfer import joint
    q = joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
    anchor = joint.read_float(ret.OUT/'bayes/model.f32',stable.read(bayes.blend.OUT/'ablation-06/freeze.json')['qual_sources']['bayes']['sha256'])
    delta = []
    for name, root in [('B3',average.OUT), ('B4',bayes.OUT)]:
        solo = stable.read(Path('experiments',f'OWN-single-{name.lower()}-transfer-20261127.json'))
        assert solo['parent_sha256']==parent['selected_sha256']
        d = joint.read_float(root/'model.f32',solo['source_sha256']).astype(float)-anchor
        np.testing.assert_array_equal(ne.clipped(q+solo['weight']*d).astype('<f4'),
                                      joint.read_float(solo['qualifying_vector'],solo['selected_sha256']))
        delta.append(d)
    a,b = delta
    common,slope = rec['weights']
    fixed_prediction = ne.clipped(q+ref['arms']['mean']['weights'][0]*((a+b)/2))
    q = ne.clipped(q+(common*((a+b)/2)+slope*((b-a)/2)*history_span('qual')))
    root = Path('artifacts/own-bayes-temporal-mix-20261127')
    root.mkdir(exist_ok=True)
    path = root/'selected.f32'
    q.astype('<f4').tofile(path)
    np.save(root/'known-selected.npy',ne.clipped(held))
    fixed_path = root/'fixed.f32'
    fixed_prediction.astype('<f4').tofile(fixed_path)
    hashes = dict(selected=ne.sha(path),fixed=ne.sha(fixed_path))
    rec.update(development=score,selected_sha256=hashes['selected'],qualifying_vector=str(path),
               known_vector=str(root/'known-selected.npy'),known_sha256=ne.sha(root/'known-selected.npy'),
               qualifying_hashes=hashes)
    save(root/'freeze.json',rec)
    ne.audit(root,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    verifier=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    verified=verifier.verify_audit(root,hashes)
    rec['qualifying']=verified['selected']
    rec['fixed_qualifying']=verified['fixed']
    rec['qualifying_delta']={k: v['rmse']-verified['fixed'][k]['rmse'] for k,v in verified['selected'].items()}
    save(Path('experiments/OWN-bayes-temporal-mix-20261127.json'),rec)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    main(parser.parse_args().export)
