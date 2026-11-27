"""Test a smooth same-day count adjustment to the frozen ordinal session contrast."""
import argparse
from pathlib import Path
import numpy as np
import own_pending_joint as pending
from own_integrated_anchor import freeze, joint, ne, ret, save, stable
from own_epoch23_factor_regularization import RESULT as PARENT
from own_session_transfer import blend

ROOT=Path('artifacts/own-ordinal-session-size-20261127')
RESULT=Path('experiments/OWN-ordinal-session-size-20261127.json')
FIXED=Path('experiments/OWN-reg-session-screen-20261127.json')


def design(role):
    user=ne.history(role,'user_idxs').astype(np.int64)
    day=ne.history(role,'dates')
    assert day.min()>=0 and day.max()<4096
    _,ix,counts=np.unique(user*4096+day,return_inverse=True,return_counts=True)
    return np.column_stack((np.ones(len(user)),np.tanh(np.log(counts[ix]/2))))


def main(export=False):
    p=stable.read(PARENT)
    fixed=stable.read(FIXED)
    assert fixed['parent_sha256']==p['selected_sha256']
    assert ne.sha(p['known_vector'])==p['known_sha256']
    ss=stable.read(pending.contrast.OUT/'selection.json')
    assert ne.sha(pending.contrast.OUT/'selection.json')==fixed['source_selection_sha256']
    d=pending.session_direction(ss,'probex')
    b=np.load(p['known_vector'])
    y=ne.history('probex','ratings').astype(float)
    fold=ne.user_folds(ne.history('probex','user_idxs'))
    g=design('probex')
    x=d[:,None]*g
    def fit(mask):
        z=x[mask]
        return np.linalg.solve(z.T@z+np.diag([150,400]),z.T@(y-b)[mask])
    held=b.copy()
    for k in range(5):
        val=fold==k
        held[val]+=d[val]*(g[val]@fit(~val)).clip(-.25,.25)
    held=ne.clipped(held)
    score=blend.metrics(held,y,fold)
    ok=all(ret.qualifies(score,r) for r in (fixed['candidate'],p['development']))
    w=fit(slice(None))
    rec=dict(model='Ordinal session contrast by number of movies on the same query day',parent_sha256=p['selected_sha256'],
             fixed= fixed['candidate'],development=score,weights=w.tolist(),accepted=bool(ok))
    if not export:
        save(RESULT,rec)
        print(score,ok)
        return
    assert stable.read(RESULT)==rec
    if ok:
        q=joint.read_float(p['qualifying_vector'],p['selected_sha256']).astype(float)
        ref=stable.read(Path('experiments/OWN-reg-session-20261127.json'))
        delta=pending.session_direction(ss,'qual')
        np.testing.assert_array_equal(ne.clipped(q+fixed['weight']*delta).astype('<f4'),
                                      joint.read_float(ref['qualifying_vector'],ref['selected_sha256']))
        freeze(ROOT,rec,held,q,delta,w,design)
        save(ROOT/'receipt.json',rec)
        save(Path('experiments/OWN-ordinal-session-size-qualifying-20261127.json'),rec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    main(parser.parse_args().export)
