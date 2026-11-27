"""Export the epoch-17 correction previously selected on held-out development users."""
from pathlib import Path
import importlib.util
import subprocess
import numpy as np
from own_integrated_snapshot import early, inputs, integrated, joint, ne, save, stable

ROOT = integrated.OUT/'epoch17'
RECEIPT = Path('experiments/OWN-integrated-epoch17-20261127.json')


def main():
    parent,saved,arm,base,anchor,older,_,y,folds = inputs()
    assert saved['improves_parent'] and saved['parent_sha256']==parent['selected_sha256']
    held,weights,score=early.evaluate(base,(older-anchor)[:,None],y,folds)
    np.testing.assert_allclose(score['folds'],saved['candidate']['folds'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(weights,saved['weight'],rtol=0,atol=1e-12)
    w=saved['weight'][0]
    ROOT.mkdir(exist_ok=True)
    combined=ROOT/'combined.f32'
    tmp=combined.with_suffix('.tmp')
    cmd=['build/netflix','eval-integrated','--data','data/processed/netflix.bin','--model',str(integrated.OUT/'stage-0.bin'),
         '--graph','artifacts/neighbors64.bin','--append-unlabeled-queries',str(ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin'),
         '--predictions',str(tmp)]
    assert ne.sha(cmd[0])==stable.read(integrated.OUT/'refit.json')['binary_sha256']
    subprocess.run(cmd,check=True)
    raw=np.memmap(tmp,'<f4','r')
    original=joint.read_float(integrated.OUT/'stage-0.f32',saved['source_sha256'])
    n=len(original)
    assert n==1408395 and len(raw)==n+2817131 and np.isfinite(raw).all()
    np.testing.assert_array_equal(raw[:n],original)
    tmp.replace(combined)
    ref=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs'][arm['anchor']]
    qref=joint.read_float(ref['vector'],arm['reference_sha256'])[n:]
    baseq=joint.read_float(parent['qualifying_vector'],parent['selected_sha256'])
    path=ROOT/'selected.f32'
    ne.clipped(baseq.astype(float)+w*(raw[n:].astype(float)-qref)).astype('<f4').tofile(path)
    np.save(ROOT/'known-selected.npy',held)
    hashes=dict(selected=ne.sha(path))
    rec=dict(model='I2 epoch 17 minus J1 on ordinal-peer ensemble',parent_sha256=parent['selected_sha256'],
             development=score,weight=w,selected_sha256=hashes['selected'],qualifying_vector=str(path),
             combined_sha256=ne.sha(combined),qualifying_hashes=hashes,known_vector=str(ROOT/'known-selected.npy'),
             known_sha256=ne.sha(ROOT/'known-selected.npy'))
    save(ROOT/'freeze.json',rec)
    stored=joint.read_float(path,hashes['selected'])
    for start in range(0,len(baseq),4096):
        rows=slice(start,min(start+4096,len(baseq)))
        delta=np.subtract(raw[n:][rows],qref[rows],dtype=np.float64)
        np.testing.assert_array_equal(stored[rows],ne.clipped(baseq[rows]+delta*w).astype('<f4'))
    ne.audit(ROOT,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    verifier=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    rec['qualifying']=verifier.verify_audit(ROOT,hashes)['selected']
    rec.update(reconstructed_rows=len(stored),different_float32_values=0)
    save(RECEIPT,rec)
    print(rec['qualifying'],flush=True)


if __name__=='__main__':
    main()
