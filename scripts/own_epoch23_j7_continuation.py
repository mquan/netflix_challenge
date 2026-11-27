"""Screen continued J2 training against its initial checkpoint on the current ensemble."""
from pathlib import Path
import numpy as np
from own_epoch23_factor_regularization import RESULT as PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

ROOT=Path('artifacts/own-epoch23-j7-continuation-20261127')
RESULT=Path('experiments/OWN-epoch23-j7-continuation-20261127.json')


def main():
    p=stable.read(PARENT)
    assert ne.sha(p['known_vector'])==p['known_sha256']
    j2=stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')['models']['J2-joint128-reg02']
    j7=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs']['J7-continuation-control128']
    assert ne.sha(j7['receipt'])==j7['receipt_sha256']
    cmd=stable.read(Path(j7['receipt']))['command']
    assert cmd[cmd.index('--init-model')+1]==j2['model_artifact']['path']
    assert cmd[cmd.index('--iterations')+1]=='6' and '--frequency-factors' not in cmd
    weak=joint.read_float(j7['vector'],j7['vector_sha256'])
    initial=joint.read_float(j2['vector'],j2['vector_sha256'])
    ix=ret.map_rows()
    held,ctrl,score,w,ok=screen(p,np.load(p['known_vector']),weak[ix].astype(float)-initial[ix])
    rec=dict(model='J7 continued rank-128 training minus its J2 warm start',parent_sha256=p['selected_sha256'],
             source_sha256=j7['vector_sha256'],initial_sha256=j2['vector_sha256'],development=score,control=ctrl,
             weights=w.tolist(),accepted=bool(ok))
    if ok:
        q=joint.read_float(p['qualifying_vector'],p['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,q,weak[1408395:].astype(float)-initial[1408395:],w)
    save(RESULT,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    main()
