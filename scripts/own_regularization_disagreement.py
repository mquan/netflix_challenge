"""Gate the rank-128 regularization correction by disagreement within and across ranks."""
from pathlib import Path

import numpy as np

from own_epoch23_factor_regularization import RESULT as PARENT
from own_integrated_anchor import freeze, gates, joint, ne, ret, save, screen, stable

ROOT = Path('artifacts/own-regularization-disagreement-20261127')
RESULT = Path('experiments/OWN-regularization-disagreement-20261127.json')


def main(rank_average=False):
    parent = stable.read(PARENT)
    assert ne.sha(parent['known_vector']) == parent['known_sha256']
    base = np.load(parent['known_vector'])
    manifest = stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')['models']
    vectors = []
    hashes = {}
    for name in ('J3-joint128-reg005','J2-joint128-reg02','J5-joint256-reg01','K1-joint256-reg02-d97-mt'):
        entry = manifest[name]
        assert ne.sha(entry['training_receipt']) == entry['receipt_sha256']
        cmd = stable.read(Path(entry['training_receipt']))['command']
        assert cmd[1] == 'joint' and cmd[cmd.index('--data')+1] == 'data/processed/netflix.bin'
        vectors.append(joint.read_float(entry['vector'],entry['vector_sha256']))
        hashes[name] = entry['vector_sha256']
    assert all(len(v) == 4225526 for v in vectors)
    assert all(parent['signals'][name] == hashes[name] for name in parent['signals'])
    rows = ret.map_rows()
    d = vectors[0].astype(float) - vectors[1]
    other = vectors[2].astype(float) - vectors[3]
    def design(role):
        ix = rows if role == 'probex' else slice(1408395,None)
        v = d[ix]
        # Direction agreement is smooth near zero so small differences have little leverage.
        concordance = np.tanh(v/.15) * np.tanh(other[ix]/.15)
        return np.column_stack((np.ones(len(v)),np.tanh(abs(v)/.25),concordance))
    result, root, model = RESULT, ROOT, __doc__
    if rank_average:
        d = .5*((vectors[2].astype(float)-vectors[0]) + (vectors[3].astype(float)-vectors[1]))
        design = gates
        result = Path('experiments/OWN-factor-rank-average-20261127.json')
        root = Path('artifacts/own-factor-rank-average-20261127')
        model = 'Mean rank-256 minus mean rank-128 forecast by user and movie rating support'
    held, control, score, w, ok = screen(parent, base, d[rows], design)
    rec = dict(model=model,parent_sha256=parent['selected_sha256'],signals=hashes,
               control=control,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        q = joint.read_float(parent['qualifying_vector'], parent['selected_sha256']).astype(float)
        freeze(root,rec,held,q,d[1408395:],w,design)
    save(result,rec)
    print(ok,score,rec.get('qualifying'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank-average', action='store_true')
    main(parser.parse_args().rank_average)
