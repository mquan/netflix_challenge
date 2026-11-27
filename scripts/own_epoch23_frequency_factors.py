"""Test a matched frequency-specific latent-factor model against its continuation control."""
from pathlib import Path
import numpy as np
from own_epoch23_gp_transfer import PARENT
from own_integrated_anchor import freeze, gates, joint, ne, ret, save, screen, stable

ROOT=Path('artifacts/own-epoch23-frequency-factors-20261127')
RESULT=Path('experiments/OWN-epoch23-frequency-factors-20261127.json')


def design(role):
    # Query-day group sizes use only the addresses of the movies to be predicted.
    uid=ne.history(role,'user_idxs').astype(np.int64)
    day=ne.history(role,'dates')
    assert day.min()>=0 and day.max()<4096
    _,inverse,counts=np.unique(uid*4096+day,return_inverse=True,return_counts=True)
    return np.column_stack((gates(role),np.tanh(np.log(counts[inverse]/2))))


def main():
    parent=stable.read(PARENT)
    assert ne.sha(parent['known_vector'])==parent['known_sha256']
    manifest=stable.read(ne.ROOT/'own-extra-joint-20261126/manifest.json')['inputs']
    vectors=[]
    hashes={}
    for name in ('J6-frequency-factors128','J7-continuation-control128'):
        entry=manifest[name]
        assert ne.sha(entry['receipt'])==entry['receipt_sha256']
        cmd=stable.read(Path(entry['receipt']))['command']
        assert cmd[cmd.index('--data')+1]=='data/processed/netflix.bin'
        assert cmd[cmd.index('--init-model')+1]=='artifacts/joint128-reg02.bin'
        assert ('--frequency-factors' in cmd)==(name=='J6-frequency-factors128')
        vectors.append(joint.read_float(entry['vector'],entry['vector_sha256']))
        hashes[name]=entry['vector_sha256']
    a,b=vectors
    assert len(a)==len(b)==4225526
    ix=ret.map_rows()
    held,ctrl,score,w,ok=screen(parent,np.load(parent['known_vector']),a[ix].astype(float)-b[ix],design)
    rec=dict(model='J6 frequency factors minus matched J7 continuation by rating support and query-day count',
             signals=hashes,parent_sha256=parent['selected_sha256'],control=ctrl,development=score,weights=w.tolist(),accepted=bool(ok))
    if ok:
        q=joint.read_float(parent['qualifying_vector'],parent['selected_sha256']).astype(float)
        freeze(ROOT,rec,held,q,a[1408395:].astype(float)-b[1408395:],w,design)
    save(RESULT,rec)
    print(score,ok,rec.get('qualifying'))


if __name__=='__main__':
    main()
