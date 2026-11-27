"""Test incremental I2R gains on the four pending corrections and the popularity ensemble."""
from pathlib import Path
import importlib.util
import time
import numpy as np
import own_pending_joint as pending
import own_resumed_factors as integrated
from own_pending_joint import joint, ret, ne, blend, stable, save

OUT = Path('artifacts/own-pending-integrated-20261127')
PARENT = Path('experiments/OWN-popularity-response-20261127.json')


def adjustment(base, delta, y, fold):
    held = base.copy()
    for k in range(5):
        v = fold == k
        held[v] += delta[v]*joint.fit(delta[~v, None], (y-base)[~v])[0]
    held = ne.clipped(held)
    return held, float(joint.fit(delta[:, None], y-base)[0]), blend.metrics(held, y, fold)


def run(parent, output, previous_screen=None, screen_only=False, receipt=None):
    output.mkdir(exist_ok=True)
    save(output/'protocol.json', dict(parent_receipt_sha256=ne.sha(parent), previous_screen_sha256=ne.sha(previous_screen) if previous_screen else None, rule='Transfer the four frozen pending corrections onto the specified verified parent. Require pooled and four improved folds against both development parents. Screen the I2R minus J1 contrast against this combination, recheck on actual replay, refit its bounded ridge-100 weight and freeze development before reading either qualifying vector.'))
    p = stable.read(parent)
    old = stable.read(pending.PARENT)
    four = stable.read(pending.OUT/'selection.json')
    assert four['selected']=='candidate' and four['parent_sha256']==old['selected_sha256']
    for rec in (p, old):
        assert ne.sha(rec['known_vector']) == rec['known_sha256']
    path = pending.OUT/'known-selected.npy'
    assert ne.sha(path)==four['known_sha256']
    base = ne.clipped(np.load(p['known_vector'])+(np.load(path)-np.load(old['known_vector'])))
    y = ne.history('probex','ratings').astype(float)
    f = ne.user_folds(ne.history('probex','user_idxs'))
    ctrl = blend.metrics(base,y,f)
    admitted = all(ret.qualifies(ctrl,r) for r in (p['development'],four['candidate']))
    previous = stable.read(previous_screen) if previous_screen else None
    if previous:
        assert previous['pending_known_sha256']==four['known_sha256'] and previous['transfer_admitted']
        admitted = admitted and ret.qualifies(ctrl,previous['transferred'])
    screen = stable.read(integrated.OUT/'selection.json')
    assert screen['selected']=='I2R'
    arm = screen['arms']['I2R']
    ref = stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs'][arm['anchor']]
    anchor = joint.read_float(ref['vector'],arm['reference_sha256'])
    ix = ret.map_rows()
    orig = joint.read_float(integrated.bayes.BANK/'051.f32',arm['source_sha256'])
    _,w,score = adjustment(base,orig[ix].astype(float)-anchor[ix],y,f)
    add = admitted and ret.qualifies(score,ctrl)
    if previous and previous['integrated_admitted']:
        add = add and ret.qualifies(score,previous['historical'])
    rec = dict(parent_sha256=p['selected_sha256'],pending_known_sha256=four['known_sha256'],
               integrated_source_sha256=arm['source_sha256'],transferred=ctrl,transfer_admitted=admitted,
               historical=score,historical_weight=w,integrated_admitted=add)
    save(output/'screen.json',rec)
    if screen_only or not admitted:
        return
    rec['selected'] = 'candidate'
    final = base
    w = 0.
    if add:
        while not (integrated.OUT/'freeze.json').exists():
            time.sleep(60)
        ir = stable.read(integrated.OUT/'freeze.json')
        if ir['selected']=='candidate':
            raw = np.memmap(integrated.OUT/'combined.f32','<f4','r')
            np.testing.assert_array_equal(raw[:len(orig)],np.fromfile(integrated.OUT/'stage-1.f32','<f4'))
            delta = raw[ix].astype(float)-anchor[ix]
            fitted, weight, actual = adjustment(base,delta,y,f)
            rec['replay_candidate'] = actual
            if ret.qualifies(actual,ctrl):
                final,w = fitted,weight
    np.save(output/'known-selected.npy',final)
    rec.update(weight=w,candidate=blend.metrics(final,y,f),known_sha256=ne.sha(output/'known-selected.npy'))
    save(output/'selection.json',rec)
    four_q = joint.await_freeze(pending.OUT)
    old_q = joint.read_float(old['qualifying_vector'],old['selected_sha256'])
    parent_q = joint.read_float(p['qualifying_vector'],p['selected_sha256'])
    q = ne.clipped(parent_q.astype(float)+(four_q.astype(float)-old_q))
    if w:
        d = raw[len(orig):].astype(float)-anchor[len(orig):]
        prior = stable.read(integrated.PARENT)
        prior_q = joint.read_float(prior['qualifying_vector'],prior['selected_sha256'])
        check = joint.read_float(integrated.OUT/'selected.f32',ir['qualifying_hashes']['selected'])
        np.testing.assert_array_equal(ne.clipped(prior_q.astype(float)+ir['weight']*d).astype('<f4'),check)
        q = ne.clipped(q+w*d)
    q.astype('<f4').tofile(output/'selected.f32')
    rec['qualifying_hashes'] = dict(selected=ne.sha(output/'selected.f32'))
    save(output/'freeze.json',rec)
    ne.audit(output,ne.LABELS)
    spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scores = mod.verify_audit(output,rec['qualifying_hashes'])['selected']
    if receipt:
        frozen = joint.read_float(output/'selected.f32', rec['qualifying_hashes']['selected'])
        assert len(frozen) == sum(group['rows'] for group in scores.values())
        for start in range(0, len(frozen), 4096):
            rows = slice(start, min(start+4096, len(frozen)))
            correction = np.subtract(four_q[rows], old_q[rows], dtype=np.float64)
            expected = ne.clipped(parent_q[rows]+correction)
            if w:
                idx = slice(len(orig)+rows.start, len(orig)+rows.stop)
                expected = ne.clipped(expected+w*np.subtract(raw[idx],anchor[idx],dtype=np.float64))
            np.testing.assert_array_equal(expected.astype('<f4'), frozen[rows])
        save(receipt, dict(model='Four pending own-model corrections with replay-selected integrated factor correction',
             parent_sha256=p['selected_sha256'], qualifying=scores, development=rec['candidate'],
             qualifying_vector=str(output/'selected.f32'), selected_sha256=rec['qualifying_hashes']['selected'],
             known_vector=str(output/'known-selected.npy'), known_sha256=rec['known_sha256'],
             reconstructed_rows=len(frozen), different_float32_values=0))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--previous-screen', type=Path)
    parser.add_argument('--screen-only', action='store_true')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    run(args.parent, args.output, args.previous_screen, args.screen_only, args.receipt)
