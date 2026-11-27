"""Test the predictive contrast between the weakly and strongly regularized rank-128 fits."""
from pathlib import Path
import numpy as np
from own_epoch23_frequency_factors import RESULT as PARENT
from own_integrated_anchor import freeze, joint, ne, ret, save, screen, stable

ROOT=Path('artifacts/own-epoch23-factor-regularization-20261127')
RESULT=Path('experiments/OWN-epoch23-factor-regularization-20261127.json')


def main(rank=128):
    parent_path,root,result=PARENT,ROOT,RESULT
    names=[('J3-joint128-reg005',128,.005),('J2-joint128-reg02',128,.02)]
    description='J3 minus J2 rank-128 correction weighted by user and movie activity'
    if rank==256:
        parent_path=RESULT
        root=Path('artifacts/own-epoch23-rank256-20261127')
        result=Path('experiments/OWN-epoch23-rank256-20261127.json')
        names=[('J5-joint256-reg01',256,.01),('K1-joint256-reg02-d97-mt',256,.02)]
        description='J5 minus K1 rank-256 correction weighted by user and movie activity'
    if rank==200:
        parent_path=RESULT
        root=Path('artifacts/own-epoch23-pq2-20261127')
        result=Path('experiments/OWN-epoch23-pq2-20261127.json')
        names=[('PQ2-factor200-frequency',200,.0015),('K1-joint256-reg02-d97-mt',256,.02)]
        description='PQ2 minus K1 correction weighted by user and movie activity'
    parent=stable.read(parent_path)
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    manifest=stable.read(ne.ROOT/'own-joint-cohort-source-20261126/manifest.json')['models']
    vectors=[]
    hashes={}
    for name,factors,reg in names:
        e=manifest[name]
        assert ne.sha(e['training_receipt'])==e['receipt_sha256']
        cmd=stable.read(Path(e['training_receipt']))['command']
        assert cmd[1]=='joint' and cmd[cmd.index('--data')+1]=='data/processed/netflix.bin'
        assert int(cmd[cmd.index('--factors')+1])==factors and float(cmd[cmd.index('--regularization')+1])==reg
        vectors.append(joint.read_float(e['vector'],e['vector_sha256']))
        hashes[name]=e['vector_sha256']
    weak,strong=vectors
    assert len(weak)==len(strong)==4225526
    ix=ret.map_rows()
    held,ctrl,score,w,ok=screen(parent,np.load(parent['known_vector']),weak[ix].astype(float)-strong[ix])
    rec=dict(model=description,
             parent_sha256=parent['selected_sha256'],signals=hashes,control=ctrl,development=score,
             weights=w.tolist(),accepted=bool(ok))
    if ok:
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(root,rec,held,q,weak[1408395:].astype(float)-strong[1408395:],w)
    save(result,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank",type=int,choices=[128,200,256],default=128)
    main(parser.parse_args().rank)
