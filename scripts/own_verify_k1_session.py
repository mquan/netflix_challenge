"""Verify the neighborhood replay, its incremental contribution, and both qualifying scores."""
import importlib.util
from pathlib import Path
import numpy as np
import own_cohort_refits as refit
import own_neighbor_experiment as ne
import own_supported_stack as stable
from own_session_factor import save

PARENT = Path('experiments/OWN-session-moments-20261127.json')
SELECTION = Path('experiments/OWN-session-moments-refits-selection-20261127.json')
OUT = Path('artifacts/own-session-moments-refits-20261127/neighbors')


def main():
    parent = stable.read(PARENT)
    prereg = stable.read(SELECTION)['neighbors']
    rec = stable.read(OUT/'freeze.json')
    assert rec['selected']=='candidate' and rec['columns']==['knn']
    assert rec['parent_sha256']==parent['selected_sha256']
    for key in ('candidate','columns','weights','parent_sha256'):
        assert rec[key]==prereg[key]
    weight, = rec['weights']
    src = refit.inputs()
    original = refit.read_float(refit.bayes.BANK/'068.f32',src['knn']['source_sha256'])
    joint = refit.read_float(src['k1']['vector'],src['k1']['vector_sha256'])
    raw_path = refit.knn.OUT/'combined.f32'
    raw = np.memmap(raw_path,'<f4','r')
    n = len(original)
    assert n==1408395 and len(raw)==len(joint)==n+2817131
    error = raw[:n].astype(float)-original
    max_diff = float(np.max(np.abs(error)))
    rms = float(np.sqrt(np.mean(error**2)))
    assert max_diff<.0003 and rms<2e-6
    p = refit.read_float(parent['qualifying_vector'],parent['selected_sha256'])
    expect = refit.read_float(OUT/'selected.f32',rec['qualifying_hashes']['selected'])
    for a in range(0,len(p),16384):
        b = min(a+16384,len(p))
        delta = raw[n+a:n+b].astype(float)-joint[n+a:n+b]
        q = np.clip(p[a:b].astype(float)+weight*delta,1.05,4.95)
        np.testing.assert_array_equal(q.astype('<f4'),expect[a:b])
    spec = importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scores = mod.verify_audit(OUT,rec['qualifying_hashes'])['selected']
    known = OUT/'known-selected.npy'
    assert ne.sha(known)==rec['known_sha256']
    r = dict(model='K1 user-neighborhood correction on session calibration',qualifying=scores,
             development=prereg['candidate'],weight=weight,parent_sha256=parent['selected_sha256'],
             qualifying_vector=str(OUT/'selected.f32'),selected_sha256=rec['qualifying_hashes']['selected'],
             known_vector=str(known),known_sha256=rec['known_sha256'],reconstructed_rows=len(expect),
             different_float32_values=0,original_probe_replay_rows=n,original_probe_replay_max=max_diff,
             original_probe_replay_rms=rms,raw_vector_sha256=ne.sha(raw_path),qualifying_labels_used_for_fit=False)
    save(Path('experiments/OWN-k1-session-20261127.json'),r)
    print(scores,flush=True)


if __name__=='__main__':
    main()
