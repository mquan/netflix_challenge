"""Test joint versus single-movie RBM inference on the activity-weighted K1 blend."""
from pathlib import Path
import numpy as np
import own_rbm_joint as rbm
from own_epoch23_gp_transfer import PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

ROOT=Path('artifacts/own-epoch23-rbm-slate-20261127')
RESULT=Path('experiments/OWN-epoch23-rbm-slate-20261127.json')


def main(trajectory=False, control=False):
    parent_path = PARENT
    root,result=ROOT,RESULT
    model='Mean joint minus single-movie conditional RBM prediction at epochs 30 and 60'
    if trajectory:
        root=Path('artifacts/own-epoch23-rbm-trajectory-20261127')
        result=Path('experiments/OWN-epoch23-rbm-trajectory-20261127.json')
        model='Epoch60 minus epoch30 native conditional RBM prediction by rating counts'
    names = ['RBM-C7-visible-30e','RBM-C7-visible-60e']
    if control:
        from own_epoch23_factor_regularization import RESULT as parent_path
        root=Path('artifacts/own-rbm-visible-control-20261127')
        result=Path('experiments/OWN-rbm-visible-control-20261127.json')
        model='Mean native C7 prediction at epochs 30 and 60 minus native C0 at epoch 10'
        names.append('RBM-C0-control-10e')
    parent=stable.read(parent_path)
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    src=stable.read(rbm.OUT/'freeze.json')
    ix=ret.map_rows()
    visible=np.fromfile(rbm.OUT/'visible.f32','<f4')
    assert len(visible)==1408395 and np.all(visible[ix]==0) and np.count_nonzero(visible==0)==len(ix)
    arms=[]
    hashes={}
    for name in names:
        path=rbm.OUT/(name+'.f32')
        hashes[name]=src['signals'][str(path)]
        matrix=joint.read_float(path,hashes[name]).reshape(-1,7)
        assert len(matrix)==len(visible)+2817131
        arms.append(matrix)
    def delta(rows):
        if control:
            return .5*(arms[0][rows,0].astype(float)+arms[1][rows,0])-arms[2][rows,0]
        if trajectory:
            return arms[1][rows,0].astype(float)-arms[0][rows,0]
        return sum(m[rows,3].astype(float)-m[rows,2] for m in arms)/len(arms)
    held,ctrl,score,w,ok=screen(parent,np.load(parent['known_vector']),delta(ix))
    rec=dict(model=model,
             parent_sha256=parent['selected_sha256'],signals=hashes,control=ctrl,development=score,
             weights=w.tolist(),accepted=bool(ok))
    if ok:
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(root,rec,held,q,delta(slice(len(visible),None)),w)
    save(result,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trajectory",action="store_true")
    mode.add_argument("--control",action="store_true")
    args = parser.parse_args()
    main(args.trajectory,args.control)
