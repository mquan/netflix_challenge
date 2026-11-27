"""Test whether regularization disagreement shared across a viewer, movie, or day predicts residuals."""
from pathlib import Path
import importlib.util

import numpy as np

from own_epoch23_factor_regularization import RESULT as PARENT
from own_integrated_anchor import blend, joint, ne, ret, save, stable

ROOT = Path('artifacts/own-regularization-groups-20261127')
RESULT = Path('experiments/OWN-regularization-groups-20261127.json')


def other_mean(ids, d, shrink):
    n = np.bincount(ids)
    total = np.bincount(ids, weights=d)
    return (total[ids]-d)/(n[ids]-1+shrink)


def design(role, d):
    user = ne.history(role,'user_idxs')
    movie = ne.history(role,'item_idxs')
    day = ne.history(role,'dates')
    _,session = np.unique(user.astype(np.int64)*4096 + day,return_inverse=True)
    assert day.min()>=0 and day.max()<4096
    return np.column_stack((other_mean(user,d,6.), other_mean(movie,d,30.),
                            other_mean(session,d,3.)))


def main(consensus=False):
    root, result, model = ROOT, RESULT, __doc__
    parent = stable.read(PARENT)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    manifest = stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')['models']
    vectors = []
    for name in ('J3-joint128-reg005','J2-joint128-reg02'):
        entry = manifest[name]
        assert ne.sha(entry['training_receipt']) == entry['receipt_sha256']
        cmd = stable.read(Path(entry['training_receipt']))['command']
        assert cmd[1]=='joint' and cmd[cmd.index('--data')+1]=='data/processed/netflix.bin'
        assert entry['vector_sha256'] == parent['signals'][name]
        vectors.append(joint.read_float(entry['vector'],entry['vector_sha256']))
    d = vectors[0].astype(float)-vectors[1]
    rows = ret.map_rows()
    probe_delta = d[rows]
    if consensus:
        model = 'Mean factor forecast minus incumbent on other queries sharing a viewer, movie, or rating day'
        root = Path(str(ROOT).replace('regularization-groups','factor-consensus-groups'))
        result = Path(str(RESULT).replace('regularization-groups','factor-consensus-groups'))
        d = (vectors[0].astype(float)+vectors[1])*.5
        probe_delta = d[rows]-base
    x = design('probex', probe_delta)
    y = ne.history('probex','ratings').astype(float)
    folds = ne.user_folds(ne.history('probex','user_idxs'))
    def fit(mask):
        z = x[mask]
        return np.linalg.solve(z.T@z + 150*np.eye(z.shape[1]), z.T@(y-base)[mask]).clip(-.5,.5)
    held = base.copy()
    for k in range(5):
        val = folds==k
        held[val] = ne.clipped(base[val]+x[val]@fit(~val))
    ctrl = blend.metrics(base,y,folds)
    np.testing.assert_allclose(ctrl['folds'],parent['development']['folds'],rtol=0,atol=1e-12)
    score = blend.metrics(held,y,folds)
    ok = ret.qualifies(score,ctrl)
    w = fit(slice(None))
    rec = dict(model=model,parent_sha256=parent['selected_sha256'],signals=parent['signals'],
               control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        root.mkdir(exist_ok=True)
        q = joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        z = design('qual',d[1408395:]-q if consensus else d[1408395:])
        path = root/'selected.f32'
        ne.clipped(q+z@w).astype('<f4').tofile(path)
        np.save(root/'known-selected.npy',held)
        hashes = dict(selected=ne.sha(path))
        rec.update(qualifying_hashes=hashes,qualifying_vector=str(path),selected_sha256=hashes['selected'],
                   known_vector=str(root/'known-selected.npy'),known_sha256=ne.sha(root/'known-selected.npy'))
        save(root/'freeze.json',rec)
        frozen = joint.read_float(path,hashes['selected'])
        for i in range(0,len(q),4096):
            sl = slice(i,i+4096)
            np.testing.assert_array_equal(frozen[sl],ne.clipped(q[sl]+z[sl]@w).astype('<f4'))
        ne.audit(root,ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        rec.update(qualifying=verifier.verify_audit(root,hashes)['selected'],reconstructed_rows=len(q),different_float32_values=0)
    save(result,rec)
    print(ok,score,rec.get('qualifying'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--consensus', action='store_true')
    main(parser.parse_args().consensus)
