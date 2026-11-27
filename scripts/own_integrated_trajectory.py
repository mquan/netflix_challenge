"""Screen the incremental late-training prediction change after the integrated contrast."""
from pathlib import Path
import argparse
import importlib.util
import subprocess
import numpy as np
from own_integrated_snapshot import early, inputs, integrated, joint, ne, ret, save, stable

OUT = Path('experiments/OWN-integrated-trajectory-screen-20261127.json')


def main():
    parent, saved, arm, base, anchor, older, later, y, folds = inputs()
    delta = later-anchor
    _, _, solo = early.evaluate(base, delta[:, None], y, folds)
    x = np.column_stack((delta, later-older))
    _, weights, score = early.evaluate(base, x, y, folds)
    accepted = all(ret.qualifies(score, control) for control in (solo, parent['development']))
    save(OUT,dict(rule='Add a separately fitted nonnegative coefficient on the epoch23 minus epoch17 change. Ridge 100, pooled and at least four better user folds against epoch23 and parent.',
                  parent_sha256=parent['selected_sha256'],epoch17_sha256=saved['source_sha256'],
                  historical_epoch23_sha256=arm['source_sha256'],candidate=score,epoch23=solo,
                  weights=weights.tolist(),accepted=bool(accepted)))
    print(score['pooled'],weights,accepted)


def export():
    screen = stable.read(OUT)
    if not screen['accepted']:
        return
    root = integrated.OUT/'trajectory'
    root.mkdir(exist_ok=True)
    parent, saved, arm, base, anchor, older, _, y, folds = inputs()
    assert screen['parent_sha256']==parent['selected_sha256'] and screen['epoch17_sha256']==saved['source_sha256']
    assert screen['historical_epoch23_sha256']==arm['source_sha256']
    replay = stable.read(integrated.OUT/'freeze.json')
    if replay['selected']!='candidate':
        save(root/'selection.json',dict(accepted=False,reason='Integrated replay rejected'))
        return
    later_path = integrated.OUT/'stage-1.f32'
    later_all = np.fromfile(later_path,'<f4')
    later = later_all[ret.map_rows()].astype(float)
    delta = later-anchor
    _, _, solo = early.evaluate(base,delta[:,None],y,folds)
    held, weights, score = early.evaluate(base,np.column_stack((delta,later-older)),y,folds)
    accepted = all(ret.qualifies(score,v) for v in (solo,parent['development']))
    rec = dict(accepted=bool(accepted),development=score,weights=weights.tolist(),parent_sha256=parent['selected_sha256'],
               replay_epoch23_sha256=ne.sha(later_path),epoch17_sha256=saved['source_sha256'])
    save(root/'selection.json',rec)
    if not accepted:
        return
    output=root/'stage-0-combined.f32'
    cmd=['build/netflix','eval-integrated','--data','data/processed/netflix.bin','--model',str(integrated.OUT/'stage-0.bin'),
         '--graph','artifacts/neighbors64.bin','--append-unlabeled-queries',str(ne.ROOT/'own-joint-cohort-source-20261126/zero-queries.bin'),
         '--predictions',str(output)]
    assert ne.sha(cmd[0])==stable.read(integrated.OUT/'refit.json')['binary_sha256']
    subprocess.run(cmd,check=True)
    first=np.memmap(output,'<f4','r')
    last=np.memmap(integrated.OUT/'combined.f32','<f4','r')
    n=len(later_all)
    assert len(first)==len(last)==n+2817131
    np.testing.assert_array_equal(first[:n],np.fromfile(integrated.OUT/'stage-0.f32','<f4'))
    np.testing.assert_array_equal(last[:n],later_all)
    ref=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs'][arm['anchor']]
    anchor=joint.read_float(ref['vector'],arm['reference_sha256'])[n:]
    q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256'])
    a=last[n:].astype(float)-anchor
    b=last[n:].astype(float)-first[n:]
    path=root/'selected.f32'
    ne.clipped(q.astype(float)+weights[0]*a+weights[1]*b).astype('<f4').tofile(path)
    np.save(root/'known-selected.npy',held)
    hashes=dict(selected=ne.sha(path))
    rec.update(qualifying_vector=str(path),selected_sha256=hashes['selected'],qualifying_hashes=hashes,
               known_vector=str(root/'known-selected.npy'),known_sha256=ne.sha(root/'known-selected.npy'))
    save(root/'freeze.json',rec)
    ne.audit(root,ne.LABELS)
    spec=importlib.util.spec_from_file_location('verify',ne.RANK/'evaluate.py')
    verifier=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    rec['qualifying']=verifier.verify_audit(root,hashes)['selected']
    save(Path('experiments/OWN-integrated-trajectory-20261127.json'),rec)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    (export if parser.parse_args().export else main)()
