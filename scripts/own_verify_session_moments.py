"""Replay frozen session calibration coefficients and independently verify the grouped scores."""
import importlib.util
from pathlib import Path
import numpy as np
import own_session_moments as experiment


def verify(design_type,out,parent_path,name,receipt_path,peer_modes=None):
    read = experiment.stable.read
    sha = experiment.ne.sha
    parent = read(parent_path)
    rec = read(out/'freeze.json')
    assert rec['selected']=='candidate' and parent['selected_sha256']==rec['parent_sha256']
    model = design_type()
    with np.load(out/'fit.npz') as fit:
        for role in ('development','qualifying'):
            if peer_modes is not None:
                model.mode=peer_modes[role]
            if role=='development':
                path = Path(parent['known_vector'])
                assert sha(path)==parent['known_sha256']
                base = np.load(path)
                rows = experiment.ret.map_rows()
                frozen = np.load(out/'known-selected.npy')
            else:
                path = Path(parent['qualifying_vector'])
                assert sha(path)==parent['selected_sha256']
                base = np.memmap(path,'<f4','r')
                rows = np.arange(model.n,len(model.fold))
                frozen = np.memmap(out/'selected.f32','<f4','r')
            assert len(rows)==len(base)==len(frozen)
            for j in range(0,len(rows),4096):
                sl = slice(j,j+4096)
                ix = rows[sl]
                features,_ = model.block(ix)
                correction = np.sum(features*fit[role][model.fold[ix]],axis=1)
                rebuilt = np.clip(base[sl].astype(float)+.35*np.clip(correction,-.18,.18),1.05,4.95)
                if role=='development':
                    np.testing.assert_allclose(rebuilt,frozen[sl],atol=1e-14,rtol=0)
                else:
                    np.testing.assert_array_equal(rebuilt.astype('<f4'),frozen[sl])
    assert sha(out/'selected.f32')==rec['qualifying_hashes']['selected']
    spec = importlib.util.spec_from_file_location('verify',experiment.ne.RANK/'evaluate.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    audit = mod.verify_audit(out,rec['qualifying_hashes'])['selected']
    r = dict(model=name,development=rec['candidate'],qualifying=audit,
             protocol=read(out/'protocol.json'),parent_sha256=rec['parent_sha256'],
             selected_sha256=rec['qualifying_hashes']['selected'],qualifying_vector=str(out/'selected.f32'),
             known_vector=str(out/'known-selected.npy'),known_sha256=sha(out/'known-selected.npy'),
             fit_sha256=sha(out/'fit.npz'),reconstructed_rows=len(rows),different_float32_values=0)
    experiment.save(receipt_path,r)


def main():
    verify(experiment.Design,experiment.OUT,experiment.PARENT,'Rating session calibration',
           Path('experiments/OWN-session-moments-20261127.json'))


if __name__=='__main__':
    main()
