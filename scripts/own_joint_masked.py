"""Test A2e's incremental signal after the three-family joint correction."""
import argparse
from pathlib import Path
import importlib.util
import numpy as np
import own_cohort_refits as joint
import own_masked_family_screen as masked
import own_neighbor_experiment as ne
import own_overnight_blend as blend
import own_retained_history as ret
import own_supported_stack as stable
from own_session_factor import save

OUT = Path("artifacts/own-joint-masked-20261127")
JOINT = Path("artifacts/own-moments-refits-20261127/joint")


def main(parent_receipt=None, output=OUT):
    output.mkdir(exist_ok=True)
    source = stable.read(Path('experiments/OWN-masked-family-selection-20261127.json'))
    assert source['selected'] == 'A2e'
    arm = source['arms']['A2e']
    if parent_receipt is None:
        parent = stable.read(Path('experiments/OWN-moments-refits-selection-20261127.json'))['joint']
        assert parent == stable.read(JOINT/'selection.json') and parent['selected'] == 'candidate'
        assert parent['parent_sha256'] == source['parent_sha256']
        known_path = JOINT/'known-selected.npy'
        expected = parent['candidate']
        source_receipt = JOINT/'selection.json'
    else:
        parent = stable.read(parent_receipt)
        known_path = Path(parent['known_vector'])
        assert ne.sha(known_path) == parent['known_sha256']
        expected = parent['development']
        source_receipt = parent_receipt
    save(output/'protocol.json',dict(design="Fit A2e minus A2h snapshot mean on top of the specified frozen parent. One bounded ridge coefficient, penalty 100. Require lower pooled RMSE and four improved user folds before scoring.",
                                     parent_receipt=str(source_receipt),parent_receipt_sha256=ne.sha(source_receipt)))
    base = np.load(known_path)
    f = ne.user_folds(ne.history('probex','user_idxs'))
    y = ne.history('probex','ratings').astype(float)
    control = blend.metrics(base,y,f)
    np.testing.assert_allclose(control['folds'],expected['folds'],atol=1e-12,rtol=0)
    ix = ret.map_rows()
    ref,label = masked.reference('A2e', ix)
    assert label == arm['reference']
    x = joint.read_float(masked.bayes.BANK/'076.f32',arm['column_sha256'])[ix].astype(float)-ref
    def fit(mask):
        xx = x[mask]
        return float(np.clip(xx@(y-base)[mask]/(xx@xx+100),0,1))
    held = base.copy()
    for k in range(5):
        val = f == k
        held[val] += fit(~val)*x[val]
    held = ne.clipped(held)
    candidate = blend.metrics(held,y,f)
    ok = ret.qualifies(candidate,control)
    weight = fit(slice(None))
    rec = dict(selected='candidate' if ok else 'control', control=control, candidate=candidate,
               weight=weight, parent_known_sha256=ne.sha(known_path), qualifying_hashes={})
    save(output/'selection.json',rec)
    print(rec, flush=True)
    if ok:
        np.save(output/'known-selected.npy',held)
        del base, held, f, y, ix, ref, x, val
        solo = joint.await_freeze(masked.OUT)
        qb = (joint.await_freeze(JOINT) if parent_receipt is None else
              joint.read_float(parent['qualifying_vector'],parent['selected_sha256'])).astype(float)
        r = stable.read(masked.OUT/'freeze.json')
        assert r['selection'] == source
        raw = joint.read_float(masked.OUT/'A2e/model.f32',r['model_sha256'])
        folder = ret.QUAL/label
        reference = joint.read_float(folder/'model.f32',stable.read(folder/'report.json')['predictions_sha256'])
        delta = raw.astype(float)-reference
        original = stable.read(masked.PARENT)
        calibration = joint.read_float(original['qualifying_vector'],original['selected_sha256'])
        np.testing.assert_array_equal(ne.clipped(calibration.astype(float)+arm['weight']*delta).astype('<f4'),solo)
        ne.clipped(qb+weight*delta).astype('<f4').tofile(output/'selected.f32')
        rec['qualifying_hashes']['selected'] = ne.sha(output/'selected.f32')
    save(output/'freeze.json',rec)
    if ok:
        ne.audit(output,ne.LABELS)
        spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_audit(output,rec['qualifying_hashes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    main(args.parent,args.output)
