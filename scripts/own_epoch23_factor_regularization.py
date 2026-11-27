"""Test the predictive contrast between the weakly and strongly regularized rank-128 fits."""
from pathlib import Path
import numpy as np
from own_epoch23_frequency_factors import RESULT as PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

ROOT=Path('artifacts/own-epoch23-factor-regularization-20261127')
RESULT=Path('experiments/OWN-epoch23-factor-regularization-20261127.json')


def main():
    parent=stable.read(PARENT)
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    manifest=stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')['models']
    vectors=[]
    hashes={}
    for name,reg in [('J3-joint128-reg005',.005),('J2-joint128-reg02',.02)]:
        e=manifest[name]
        assert ne.sha(e['training_receipt'])==e['receipt_sha256']
        cmd=stable.read(Path(e['training_receipt']))['command']
        assert cmd[1]=='joint' and cmd[cmd.index('--data')+1]=='data/processed/netflix.bin'
        assert cmd[cmd.index('--factors')+1]=='128' and float(cmd[cmd.index('--regularization')+1])==reg
        vectors.append(joint.read_float(e['vector'],e['vector_sha256']))
        hashes[name]=e['vector_sha256']
    weak,strong=vectors
    assert len(weak)==len(strong)==4225526
    ix=ret.map_rows()
    held,ctrl,score,w,ok=screen(parent,np.load(parent['known_vector']),weak[ix].astype(float)-strong[ix])
    rec=dict(model='J3 minus J2 rank-128 correction weighted by user and movie activity',
             parent_sha256=parent['selected_sha256'],signals=hashes,control=ctrl,development=score,
             weights=w.tolist(),accepted=bool(ok))
    if ok:
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,q,weak[1408395:].astype(float)-strong[1408395:],w)
    save(RESULT,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    main()
